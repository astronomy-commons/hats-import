"""Create columnar index of hats table using dask for parallelization"""

import dask.dataframe as dd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from dask import delayed
from hats.io import file_io, paths
from hats.pixel_math.spatial_index import SPATIAL_INDEX_COLUMN

INDEX_DATA_PAGE_SIZE = 16 * 1024


def _read_leaf_file(
    input_file_and_pixel,
    *,
    include_columns: list[str] | None = None,
    include_healpix_29: bool = False,
    drop_duplicates: bool = False,
    schema=None,
    include_order_pixel: bool = False,
    indexing_base_column: str | None = None,
):
    """Mapping function called once per input file.

    Reads the leaf parquet file, and returns with appropriate columns and duplicates dropped."""
    input_file, input_pixel = input_file_and_pixel
    data = file_io.read_parquet_file_to_pandas(
        input_file,
        columns=include_columns,
        schema=schema,
    )
    if indexing_base_column:
        data = data.explode([indexing_base_column])

    if data.index.name == SPATIAL_INDEX_COLUMN:
        data = data.reset_index()
    if not include_healpix_29 and SPATIAL_INDEX_COLUMN in data.columns:
        data = data.drop(columns=[SPATIAL_INDEX_COLUMN])
    if include_order_pixel:
        length = len(data)
        data["Norder"] = np.full(length, fill_value=input_pixel.order, dtype=np.uint8)
        data["Npix"] = np.full(length, fill_value=input_pixel.pixel, dtype=np.uint64)

    if drop_duplicates:
        data = data.drop_duplicates()
    return data


@delayed
def _write_index_partition(data, output_file, schema, write_table_kwargs):
    """Write a sorted partition with its index as a regular column and return the row count."""
    table = pa.Table.from_pandas(data, schema=schema, preserve_index=True, nthreads=1)
    # from_pandas adds pandas metadata even when the supplied schema has none.
    pq.write_table(
        table.replace_schema_metadata(), output_file.path, filesystem=output_file.fs, **write_table_kwargs
    )
    return len(table)


def create_index(args, client):
    """Read primary column, indexing column, and other payload data,
    and write to catalog directory."""
    include_columns = [args.indexing_column]
    if args.extra_columns:
        include_columns.extend(args.extra_columns)
    if args.include_healpix_29:
        include_columns.append(SPATIAL_INDEX_COLUMN)

    index_dir = file_io.get_upath(args.catalog_path / "dataset" / "index")

    data = dd.from_map(
        _read_leaf_file,
        [
            (
                paths.pixel_catalog_file(
                    catalog_base_dir=args.input_catalog.catalog_base_dir,
                    pixel=pixel,
                    npix_suffix=args.input_catalog.catalog_info.npix_suffix,
                ),
                pixel,
            )
            for pixel in args.input_catalog.get_healpix_pixels()
        ],
        include_columns=include_columns,
        include_healpix_29=args.include_healpix_29,
        drop_duplicates=args.drop_duplicates,
        schema=args.input_catalog.schema,
        include_order_pixel=args.include_order_pixel,
        indexing_base_column=args.indexing_base_column,
    )

    ## NB: for indexes on nested columns, the explode operation will rename the field.
    ## We will still want to query based on the typical nested name, so we need to
    ## do some extra work to track and rename the primary index column.
    index_name = args.indexing_column
    if args.indexing_base_column:
        index_name = args.indexing_column.split(".")[-1]

    if args.division_hints is not None and len(args.division_hints) > 2:
        data = data.set_index(index_name, divisions=args.division_hints)
    else:
        # Try to avoid this! It's expensive! See:
        # https://docs.dask.org/en/latest/generated/dask.dataframe.DataFrame.set_index.html
        data = data.set_index(index_name)

    data = data.repartition(partition_size=args.compute_partition_size)

    if args.indexing_base_column:
        data.index = data.index.rename(args.indexing_column, sorted_index=True)

    # Preserve the physical column order (index last) when computing sorting columns.
    meta = data._meta_nonempty  # pylint: disable=protected-access
    output_schema = pa.Schema.from_pandas(meta, preserve_index=True).remove_metadata()
    sorting_columns = pq.SortingColumn.from_ordering(output_schema, [(args.indexing_column, "ascending")])
    write_table_kwargs = file_io.get_parquet_write_table_kwargs(
        output_schema,
        write_table_kwargs={"data_page_size": INDEX_DATA_PAGE_SIZE, "sorting_columns": sorting_columns}
        | (args.write_table_kwargs or {}),
    )

    index_dir.mkdir(parents=True, exist_ok=True)
    writes = [
        _write_index_partition(part, index_dir / f"part.{i}.parquet", output_schema, write_table_kwargs)
        for i, part in enumerate(data.to_delayed())
    ]
    return sum(client.gather(client.compute(writes)))
