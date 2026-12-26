"""Tests for importing catalogs with nested and tensor columns.

A ``FileReader`` must yield tables whose nested and tensor columns use the
Arrow types that nested-pandas recognises:

- nested (e.g. light curve) columns as a struct of lists,
  ``struct<mjd: list<double>, mag: list<double>>``;
- tensor (e.g. image cutout) columns as the Arrow fixed-shape tensor
  extension type, ``extension<arrow.fixed_shape_tensor[...]>``.

See the "Nested and Tensor Columns" section of the file readers
documentation for examples of how to generate these types.
"""

import warnings

import nested_pandas as npd
import numpy as np
import numpy.testing as npt
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.units import UnitsWarning
from hats import read_hats
from nested_pandas.nestedframe.io import from_pyarrow

import hats_import.catalog.run_import as runner
from hats_import.catalog.arguments import ImportArguments
from hats_import.catalog.file_readers import FitsReader, InputReader


def make_nested_tensor_table():
    """Build a table with one nested, one tensor and one fixed-size list column."""
    light_curve = pa.StructArray.from_arrays(
        [
            pa.array([[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]),
            pa.array([[10.0, 11.0], [12.0], [13.0, 14.0, 15.0]]),
            pa.array([["g", "r"], ["g"], ["g", "r", "i"]]),
        ],
        fields=[
            pa.field("mjd", pa.list_(pa.float64())),
            pa.field("mag", pa.list_(pa.float64())),
            pa.field("band", pa.list_(pa.string())),
        ],
    )
    flux = pa.FixedShapeTensorArray.from_numpy_ndarray(np.arange(18, dtype=np.float32).reshape(3, 2, 3))
    coeff = pa.FixedSizeListArray.from_arrays(pa.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 2)
    return pa.table(
        {
            "id": [1, 2, 3],
            "ra": [10.0, 10.1, 10.2],
            "dec": [0.0, 0.1, 0.2],
            "lc": light_curve,
            "flux": flux,
            "coeff": coeff,
        }
    )


class NestedTensorReader(InputReader):
    """Reader yielding a table with nested and tensor columns."""

    def read(self, input_file, read_columns=None):
        table = make_nested_tensor_table()
        if read_columns is not None:
            table = table.select(read_columns)
        yield table


def test_reader_output_detected_by_nested_pandas():
    """Struct-of-lists and fixed-shape tensor columns are detected as such."""
    table = next(NestedTensorReader().read("input.parquet"))

    assert pa.types.is_struct(table.schema.field("lc").type)
    assert table.schema.field("flux").type == pa.fixed_shape_tensor(pa.float32(), (2, 3))

    frame = from_pyarrow(table)
    assert frame.nested_columns == ["lc"]
    assert frame.get_subcolumns() == ["lc.mjd", "lc.mag", "lc.band"]
    assert isinstance(frame["lc"].dtype, npd.NestedDtype)
    assert isinstance(frame["flux"].dtype, npd.TensorDtype)
    npt.assert_array_equal(frame["flux"].iloc[0], np.arange(6, dtype=np.float32).reshape(2, 3))
    # A plain fixed-size list column is neither nested nor a tensor column.
    assert not isinstance(frame["coeff"].dtype, (npd.NestedDtype, npd.TensorDtype))


def test_list_of_structs_can_be_converted_to_struct_of_lists():
    """The documented conversion turns list<struct> into the nested struct<list> type."""
    table = pa.table(
        {
            "id": [1, 2],
            "lc": pa.array(
                [[{"mjd": 1.0, "mag": 10.0}, {"mjd": 2.0, "mag": 11.0}], [{"mjd": 3.0, "mag": 12.0}]],
                type=pa.list_(pa.struct([("mjd", pa.float64()), ("mag", pa.float64())])),
            ),
        }
    )
    assert pa.types.is_list(table.schema.field("lc").type)

    converted = pa.Table.from_pandas(
        from_pyarrow(table).to_pandas(), preserve_index=False
    ).replace_schema_metadata()

    assert pa.types.is_struct(converted.schema.field("lc").type)
    frame = from_pyarrow(converted)
    assert frame.nested_columns == ["lc"]
    assert frame.get_subcolumns() == ["lc.mjd", "lc.mag"]


def test_fits_reader_tensor_detection(formats_fits_tensor):
    """FitsReader(flatten_tensors=False) yields columns detected as tensors."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UnitsWarning)
        table = next(FitsReader(flatten_tensors=False).read(formats_fits_tensor))
        frame = from_pyarrow(table)
        assert isinstance(frame["FLUX"].dtype, npd.TensorDtype)
        assert list(frame["FLUX"].dtype.pyarrow_dtype.shape) == [5, 5]
        assert frame["FLUX"].iloc[0].shape == (5, 5)

        # The default flattens tensors into fixed-size lists, which are
        # not detected as tensor columns.
        table = next(FitsReader(flatten_tensors=True).read(formats_fits_tensor))
        frame = from_pyarrow(table)
        assert table.schema.field("FLUX").type == pa.list_(pa.float32(), 25)
        assert not isinstance(frame["FLUX"].dtype, npd.TensorDtype)


@pytest.mark.dask
def test_nested_and_tensor_columns_round_trip(tmp_path, dask_client):
    """Nested and tensor columns survive the import pipeline with types intact."""
    input_file = tmp_path / "input.parquet"
    pq.write_table(make_nested_tensor_table(), input_file)

    args = ImportArguments(
        output_artifact_name="nested_tensor",
        input_file_list=[input_file],
        file_reader=NestedTensorReader(),
        output_path=tmp_path,
        dask_tmp=tmp_path,
        highest_healpix_order=2,
        pixel_threshold=3_000,
        progress_bar=False,
    )
    runner.run(args, dask_client)

    catalog = read_hats(args.catalog_path)
    assert catalog.catalog_info.total_rows == 3

    # The catalog schema keeps the nested struct<list> and tensor types.
    assert pa.types.is_struct(catalog.schema.field("lc").type)
    assert catalog.schema.field("flux").type == pa.fixed_shape_tensor(pa.float32(), (2, 3))

    output_files = sorted((args.catalog_path / "dataset").rglob("*.parquet"))
    assert len(output_files) == 1
    frame = npd.read_parquet(output_files[0])
    assert frame.nested_columns == ["lc"]
    assert frame.get_subcolumns() == ["lc.mjd", "lc.mag", "lc.band"]
    assert isinstance(frame["flux"].dtype, npd.TensorDtype)

    frame = frame.sort_values("id").reset_index(drop=True)
    npt.assert_array_equal(np.stack(frame["flux"].tolist()), np.arange(18, dtype=np.float32).reshape(3, 2, 3))
    assert list(frame["lc"].iloc[2]["mjd"]) == [4.0, 5.0, 6.0]

    # Individual nested subcolumns can be loaded on their own.
    partial = npd.read_parquet(output_files[0], columns=["lc.mjd"])
    assert partial.nested_columns == ["lc"]
    assert partial.get_subcolumns() == ["lc.mjd"]
