import shutil

import hats
import pandas as pd
import pyarrow.parquet as pq
import pytest
from hats import HealpixPixel, read_hats
from hats.io import paths

import hats_import.catalog.run_import as runner
from hats_import.association.arguments import AssociationArguments
from hats_import.catalog import ImportArguments
from hats_import.catalog.file_readers import ParquetPyarrowReader


def test_reimport_arguments(tmp_path, small_sky_object_catalog):
    args = ImportArguments.reimport_from_hats(
        small_sky_object_catalog, tmp_path, addl_hats_properties={"obs_regime": "Optical"}
    )
    catalog = hats.read_hats(small_sky_object_catalog)
    file_paths = [
        hats.io.pixel_catalog_file(catalog.catalog_base_dir, p) for p in catalog.get_healpix_pixels()
    ]
    assert args.catalog_type == catalog.catalog_info.catalog_type
    assert args.ra_column == catalog.catalog_info.ra_column
    assert args.dec_column == catalog.catalog_info.dec_column
    assert args.input_paths == file_paths
    assert isinstance(args.file_reader, ParquetPyarrowReader)
    assert args.output_artifact_name == catalog.catalog_name
    assert args.expected_total_rows == catalog.catalog_info.total_rows
    assert args.addl_hats_properties == catalog.catalog_info.extra_dict(by_alias=True) | {
        "hats_cols_default": catalog.catalog_info.default_columns,
        "hats_npix_suffix": catalog.catalog_info.npix_suffix,
        "obs_regime": "Optical",
    }
    assert args.use_healpix_29
    assert not args.add_healpix_29


def test_reimport_arguments_constant(tmp_path, small_sky_object_catalog):
    args = ImportArguments.reimport_from_hats(small_sky_object_catalog, tmp_path, constant_healpix_order=6)
    catalog = hats.read_hats(small_sky_object_catalog)
    file_paths = [
        hats.io.pixel_catalog_file(catalog.catalog_base_dir, p) for p in catalog.get_healpix_pixels()
    ]
    assert args.catalog_type == catalog.catalog_info.catalog_type
    assert args.ra_column == catalog.catalog_info.ra_column
    assert args.dec_column == catalog.catalog_info.dec_column
    assert args.input_paths == file_paths
    assert isinstance(args.file_reader, ParquetPyarrowReader)
    assert args.output_artifact_name == catalog.catalog_name
    assert args.expected_total_rows == catalog.catalog_info.total_rows
    assert args.addl_hats_properties == catalog.catalog_info.extra_dict(by_alias=True) | {
        "hats_cols_default": catalog.catalog_info.default_columns,
        "hats_npix_suffix": catalog.catalog_info.npix_suffix,
    }
    assert args.use_healpix_29
    assert not args.add_healpix_29


def test_reimport_arguments_extra_kwargs(tmp_path, small_sky_object_catalog):
    output_name = "small_sky_higher_order"
    pixel_thresh = 100
    args = ImportArguments.reimport_from_hats(
        small_sky_object_catalog,
        tmp_path,
        pixel_threshold=pixel_thresh,
        output_artifact_name=output_name,
        highest_healpix_order=2,
    )
    catalog = hats.read_hats(small_sky_object_catalog)
    file_paths = [
        hats.io.pixel_catalog_file(catalog.catalog_base_dir, p) for p in catalog.get_healpix_pixels()
    ]
    assert args.catalog_type == catalog.catalog_info.catalog_type
    assert args.ra_column == catalog.catalog_info.ra_column
    assert args.dec_column == catalog.catalog_info.dec_column
    assert args.input_paths == file_paths
    assert isinstance(args.file_reader, ParquetPyarrowReader)
    assert args.output_artifact_name == output_name
    assert args.pixel_threshold == pixel_thresh
    assert args.expected_total_rows == catalog.catalog_info.total_rows
    assert args.addl_hats_properties == catalog.catalog_info.extra_dict(by_alias=True) | {
        "hats_cols_default": catalog.catalog_info.default_columns,
        "hats_npix_suffix": catalog.catalog_info.npix_suffix,
    }
    assert args.use_healpix_29
    assert not args.add_healpix_29


def test_reimport_arguments_npix_dir(tmp_path, small_sky_source_npix_dir_catalog):
    """Leaf pixel directories are expanded into all of their files."""
    catalog_dir = tmp_path / "catalog"
    shutil.copytree(small_sky_source_npix_dir_catalog, catalog_dir)
    args = ImportArguments.reimport_from_hats(catalog_dir, tmp_path)
    assert len(args.input_paths) == 14
    leaf_dir = catalog_dir / "dataset" / "Norder=0" / "Dir=0" / "Npix=4"
    shutil.copy(leaf_dir / "Npix=4.parquet", leaf_dir / "part1.parquet")
    args = ImportArguments.reimport_from_hats(catalog_dir, tmp_path)
    assert len(args.input_paths) == 15
    leaf_files = {path.name for path in args.input_paths if path.parent.name == "Npix=4"}
    assert leaf_files == {"Npix=4.parquet", "part1.parquet"}


def test_reimport_arguments_empty_dir(tmp_path):
    wrong_input_path = tmp_path / "nonsense"
    with pytest.raises(FileNotFoundError):
        ImportArguments.reimport_from_hats(wrong_input_path, tmp_path)


def test_reimport_arguments_invalid_dir(wrong_files_and_rows_dir, tmp_path):
    with pytest.raises(ValueError):
        ImportArguments.reimport_from_hats(wrong_files_and_rows_dir, tmp_path)


def test_reimport_arguments_catalog_collection(test_data_dir, small_sky_object_catalog, tmp_path):
    wrong_input_path = test_data_dir / "small_sky_collection"
    args = ImportArguments.reimport_from_hats(wrong_input_path, tmp_path)

    catalog = hats.read_hats(small_sky_object_catalog)
    assert len(args.input_paths) == len(catalog.get_healpix_pixels())
    assert args.catalog_type == catalog.catalog_info.catalog_type
    assert args.ra_column == catalog.catalog_info.ra_column
    assert args.dec_column == catalog.catalog_info.dec_column


def test_reimport_arguments_association(small_sky_object_source_association, tmp_path):
    args = AssociationArguments.reimport_from_hats(small_sky_object_source_association, tmp_path)

    catalog = hats.read_hats(small_sky_object_source_association)
    assert len(args.input_paths) == len(catalog.get_healpix_pixels())
    assert args.catalog_type == catalog.catalog_info.catalog_type
    assert isinstance(args.file_reader, ParquetPyarrowReader)
    assert args.output_artifact_name == catalog.catalog_name
    assert args.expected_total_rows == catalog.catalog_info.total_rows
    assert args.use_healpix_29
    assert not args.add_healpix_29

    association_properties = {
        "primary_catalog": catalog.catalog_info.primary_catalog,
        "primary_column": catalog.catalog_info.primary_column,
        "primary_column_association": catalog.catalog_info.primary_column_association,
        "join_catalog": catalog.catalog_info.join_catalog,
        "join_column": catalog.catalog_info.join_column,
        "join_column_association": catalog.catalog_info.join_column_association,
        "assn_max_separation": catalog.catalog_info.assn_max_separation,
        "contains_leaf_files": catalog.catalog_info.contains_leaf_files,
    }
    assert args.addl_hats_properties == catalog.catalog_info.extra_dict(by_alias=True) | {
        **association_properties,
        "hats_cols_default": catalog.catalog_info.default_columns,
        "hats_npix_suffix": catalog.catalog_info.npix_suffix,
    }


def test_reimport_arguments_association_wrong_catalog_type(small_sky_object_catalog, tmp_path):
    with pytest.raises(ValueError, match="type `association`"):
        AssociationArguments.reimport_from_hats(small_sky_object_catalog, tmp_path)


@pytest.mark.dask()
def test_run_reimport(
    dask_client,
    small_sky_object_catalog,
    tmp_path,
):
    output_name = "small_sky_higher_order"
    pixel_thresh = 100
    args = ImportArguments.reimport_from_hats(
        small_sky_object_catalog,
        tmp_path,
        pixel_threshold=pixel_thresh,
        output_artifact_name=output_name,
        highest_healpix_order=1,
        addl_hats_properties={"obs_regime": "Optical"},
    )
    assert isinstance(args, ImportArguments)

    runner.run(args, dask_client)

    old_cat = read_hats(small_sky_object_catalog)

    # Check that the catalog metadata file exists
    catalog = read_hats(args.catalog_path)
    assert catalog.on_disk
    assert catalog.catalog_path == args.catalog_path
    assert catalog.catalog_info.ra_column == old_cat.catalog_info.ra_column
    assert catalog.catalog_info.dec_column == old_cat.catalog_info.dec_column
    assert catalog.catalog_info.total_rows == old_cat.catalog_info.total_rows
    assert catalog.catalog_info.healpix_column == old_cat.catalog_info.healpix_column == "_healpix_29"
    assert catalog.catalog_info.healpix_order == old_cat.catalog_info.healpix_order == 29
    assert len(old_cat.catalog_info.default_columns) > 0
    assert catalog.catalog_info.default_columns == old_cat.catalog_info.default_columns
    extra_properties = catalog.catalog_info.extra_dict()
    old_extra_properties = old_cat.catalog_info.extra_dict()
    assert extra_properties["obs_regime"] == "Optical"
    assert extra_properties["hats_creation_date"] != old_extra_properties["hats_creation_date"]
    assert extra_properties["hats_builder"] != old_extra_properties["hats_builder"]
    assert len(catalog.get_healpix_pixels()) == 4
    assert catalog.schema == old_cat.schema

    # Check that the schema is correct for leaf parquet and _metadata files
    original_common_md = paths.get_common_metadata_pointer(old_cat.catalog_base_dir)
    expected_parquet_schema = pq.read_metadata(original_common_md).schema.to_arrow_schema()
    new_schema = paths.get_common_metadata_pointer(catalog.catalog_base_dir)
    schema = pq.read_metadata(new_schema).schema.to_arrow_schema()
    assert schema.equals(expected_parquet_schema)
    schema = pq.read_metadata(args.catalog_path / "dataset" / "_metadata").schema.to_arrow_schema()
    assert schema.equals(expected_parquet_schema)
    output_file = args.catalog_path / "dataset" / "Norder=1" / "Dir=0" / "Npix=44.parquet"
    schema = pq.read_metadata(output_file).schema.to_arrow_schema()
    assert schema.equals(expected_parquet_schema)

    # Check that, when re-loaded as a pandas dataframe, the appropriate numeric types are used.
    data_frame = pd.read_parquet(output_file, engine="pyarrow")
    expected_dtypes = expected_parquet_schema.empty_table().to_pandas().dtypes
    assert data_frame.dtypes.equals(expected_dtypes)

    # Check that the fits files exist
    pointmap_file = paths.get_point_map_file_pointer(args.catalog_path)
    assert pointmap_file.exists()
    skymap_file = paths.get_skymap_file_pointer(args.catalog_path)
    assert skymap_file.exists()


@pytest.mark.dask(timeout=10)
def test_run_reimport_association(dask_client, small_sky_object_source_association, tmp_path):
    output_name = "small_sky_assn_smaller_order"
    args = AssociationArguments.reimport_from_hats(
        small_sky_object_source_association,
        tmp_path,
        constant_healpix_order=0,
        output_artifact_name=output_name,
    )
    assert isinstance(args, AssociationArguments)

    runner.run(args, dask_client)

    old_cat = read_hats(small_sky_object_source_association)

    # Check that the catalog metadata file exists
    catalog = read_hats(args.catalog_path)
    assert catalog.on_disk
    assert catalog.catalog_path == args.catalog_path
    assert catalog.catalog_info.total_rows == old_cat.catalog_info.total_rows
    assert catalog.get_healpix_pixels() == [HealpixPixel(0, 11)]
    assert catalog.catalog_info.primary_catalog == old_cat.catalog_info.primary_catalog
    assert catalog.catalog_info.primary_column == old_cat.catalog_info.primary_column
    assert catalog.catalog_info.primary_column_association == old_cat.catalog_info.primary_column_association
    assert catalog.catalog_info.join_catalog == old_cat.catalog_info.join_catalog
    assert catalog.catalog_info.join_column == old_cat.catalog_info.join_column
    assert catalog.catalog_info.join_column_association == old_cat.catalog_info.join_column_association

    # Check that the schema is correct for leaf parquet and _metadata files
    original_common_md = paths.get_common_metadata_pointer(old_cat.catalog_base_dir)
    expected_parquet_schema = pq.read_metadata(original_common_md).schema.to_arrow_schema()
    new_schema = paths.get_common_metadata_pointer(catalog.catalog_base_dir)
    schema = pq.read_metadata(new_schema).schema.to_arrow_schema()
    assert schema.equals(expected_parquet_schema)
    schema = pq.read_metadata(args.catalog_path / "dataset" / "_metadata").schema.to_arrow_schema()
    assert schema.equals(expected_parquet_schema)
    output_file = args.catalog_path / "dataset" / "Norder=0" / "Dir=0" / "Npix=11.parquet"
    schema = pq.read_metadata(output_file).schema.to_arrow_schema()
    assert schema.equals(expected_parquet_schema)

    # Check that, when re-loaded as a pandas dataframe, the appropriate numeric types are used.
    data_frame = pd.read_parquet(output_file, engine="pyarrow")
    expected_dtypes = expected_parquet_schema.empty_table().to_pandas().dtypes
    assert data_frame.dtypes.equals(expected_dtypes)

    # Check that the fits files do not exist
    pointmap_file = paths.get_point_map_file_pointer(args.catalog_path)
    assert not pointmap_file.exists()
    skymap_file = paths.get_skymap_file_pointer(args.catalog_path)
    assert not skymap_file.exists()


@pytest.mark.dask(timeout=10)
def test_reimport_with_nested(small_sky_nested_catalog, tmp_path, dask_client):
    output_name = "small_sky_higher_order"
    pixel_thresh = 100
    default_columns_with_nested = ["id", "lc.mjd", "lc.mag", "lc.band"]
    args = ImportArguments.reimport_from_hats(
        small_sky_nested_catalog,
        tmp_path,
        pixel_threshold=pixel_thresh,
        output_artifact_name=output_name,
        highest_healpix_order=1,
        progress_bar=False,
        addl_hats_properties={"hats_cols_default": default_columns_with_nested},
    )
    assert isinstance(args, ImportArguments)

    runner.run(args, dask_client)

    catalog = read_hats(args.catalog_path)
    assert catalog.catalog_info.default_columns == default_columns_with_nested


@pytest.mark.dask(timeout=10)
def test_reimport_with_existing_pixels(small_sky_object_catalog, tmp_path, dask_client):
    args = ImportArguments.reimport_from_hats(
        small_sky_object_catalog,
        tmp_path,
        output_artifact_name="small_sky_existing_pixels",
        lowest_healpix_order=0,
        highest_healpix_order=2,
        progress_bar=False,
        existing_pixels=[(1, 44)],
    )
    assert isinstance(args, ImportArguments)
    runner.run(args, dask_client)
    catalog = read_hats(args.catalog_path)
    assert catalog.get_healpix_pixels() == [HealpixPixel(1, p) for p in range(44, 48)]
