from __future__ import annotations

from collections import namedtuple
from typing import TYPE_CHECKING

import pyarrow.dataset as ds
import pyarrow.parquet as pq
from hats.catalog import PartitionInfo
from hats.io import file_io, parquet_metadata, paths
from hats.io.summary_file import write_catalog_summary_file, write_partition_info_png
from hats.io.validation import is_valid_catalog

import hats_import.margin_cache.margin_cache_map_reduce as mcmr
from hats_import.margin_cache.margin_cache_resume_plan import MarginCachePlan

if TYPE_CHECKING:
    from hats_import.margin_cache.margin_cache_arguments import MarginCacheArguments

# pylint: disable=too-many-locals,too-many-arguments,too-many-statements


# namedtuple replica of pyarrow's SortOptions because pyarrow is not pickleable
_SortOptions = namedtuple("_SortOptions", ("sort_keys", "null_placement"))


def _get_sort_ordering(args: MarginCacheArguments) -> _SortOptions | None:
    """Get data sorting information from the source catalog."""
    # Assumes all main catalog partition files share the same sort order.
    first_partition = paths.pixel_catalog_file(
        args.input_catalog_path,
        args.catalog.get_healpix_pixels()[0],
        npix_suffix=args.catalog.catalog_info.npix_suffix,
    )
    first_file = ds.dataset(first_partition.path, filesystem=first_partition.fs, format="parquet").files[0]
    metadata = pq.read_metadata(first_file, filesystem=first_partition.fs)
    if metadata.num_row_groups == 0 or not metadata.row_group(0).sorting_columns:
        return None
    sort_keys, null_placement = pq.SortingColumn.to_ordering(
        metadata.schema.to_arrow_schema(), metadata.row_group(0).sorting_columns
    )
    return _SortOptions(sort_keys, null_placement)


def generate_margin_cache(args, client):
    """Generate a margin cache for a given input catalog.
    The input catalog must be in hats format.

    Args:
        args (MarginCacheArguments): A valid `MarginCacheArguments` object.
        client (dask.distributed.Client): A dask distributed client object.
    """
    resume_plan = MarginCachePlan(args)
    original_catalog_metadata = paths.get_common_metadata_pointer(args.input_catalog_path)

    if not resume_plan.is_mapping_done():
        futures = []
        for mapping_key, pix in resume_plan.get_remaining_map_keys():
            partition_file = paths.pixel_catalog_file(
                args.input_catalog_path, pix, npix_suffix=args.catalog.catalog_info.npix_suffix
            )
            futures.append(
                client.submit(
                    mcmr.map_pixel_shards,
                    partition_file=partition_file,
                    source_pixel=pix,
                    mapping_key=mapping_key,
                    original_catalog_metadata=original_catalog_metadata,
                    margin_pair_file=resume_plan.margin_pair_file,
                    output_path=args.tmp_path,
                    margin_order=args.margin_order,
                    healpix_column=args.catalog.catalog_info.healpix_column,
                    healpix_order=args.catalog.catalog_info.healpix_order,
                )
            )
        resume_plan.wait_for_mapping(futures)

    with resume_plan.print_progress(total=1, stage_name="Binning") as step_progress:
        total_rows = resume_plan.get_mapping_total()
        step_progress.update(1)

    if not resume_plan.is_reducing_done():
        sort_options = _get_sort_ordering(args)
        futures = []
        for reducing_key, pix in resume_plan.get_remaining_reduce_keys():
            futures.append(
                client.submit(
                    mcmr.reduce_margin_shards,
                    intermediate_directory=args.tmp_path,
                    reducing_key=reducing_key,
                    output_path=args.catalog_path,
                    partition_order=pix.order,
                    partition_pixel=pix.pixel,
                    delete_intermediate_parquet_files=args.delete_intermediate_parquet_files,
                    npix_suffix=args.npix_suffix,
                    npix_parquet_name=args.npix_parquet_name,
                    sort_options=sort_options,
                    write_table_kwargs=args.write_table_kwargs,
                )
            )
        resume_plan.wait_for_reducing(futures)

    with resume_plan.print_progress(total=8, stage_name="Finishing") as step_progress:
        # pylint: disable=duplicate-code
        if total_rows > 0:
            metadata_total_rows = parquet_metadata.write_parquet_metadata(
                args.catalog_path,
                create_metadata=args.create_metadata,
                create_thumbnail=args.create_thumbnail,
                create_per_partition_stats=args.create_per_partition_stats,
            )
            if metadata_total_rows != total_rows:
                raise ValueError(
                    f"Wrote unexpected number of rows ({total_rows} expected, {metadata_total_rows} written)"
                )
            step_progress.update(1)
            metadata_path = paths.get_parquet_metadata_pointer(args.catalog_path)
            partition_info = PartitionInfo.read_from_dir(args.catalog_path)
        else:
            schema = args.catalog.schema
            common_metadata_path = paths.get_common_metadata_pointer(args.catalog_path)
            file_io.make_directory(common_metadata_path.parent, exist_ok=True)
            pq.write_metadata(schema, common_metadata_path.path, filesystem=common_metadata_path.fs)
            if args.create_metadata:
                metadata_path = paths.get_parquet_metadata_pointer(args.catalog_path)
                pq.write_metadata(schema, metadata_path.path, filesystem=metadata_path.fs)

            step_progress.update(1)

            # Create empty partition info
            partition_info = PartitionInfo.from_healpix([])

        # For empty catalogs, create a minimal partition info file directly
        partition_info_file = paths.get_partition_info_pointer(args.catalog_path)
        partition_info.write_to_file(partition_info_file)
        step_progress.update(1)

        highest_order = (
            args.catalog.partition_info.get_highest_order()
            if total_rows == 0
            else partition_info.get_highest_order()
        )

        margin_catalog_info = args.to_table_properties(
            int(total_rows),
            highest_order,
            partition_info.calculate_fractional_coverage(),
        )
        margin_catalog_info.to_properties_file(args.catalog_path)
        step_progress.update(1)

        # Respect delete_intermediate_parquet_files / delete_resume_log_files,
        # as the catalog pipeline does, instead of always removing tmp_path.
        resume_plan.clean_resume_files()
        step_progress.update(1)

        if args.create_partition_info_png and total_rows > 0:
            write_partition_info_png(args.catalog_path)
        step_progress.update(1)
        if args.create_summary_html:
            write_catalog_summary_file(args.catalog_path, **args.create_summary_html_kwargs)
        step_progress.update(1)
        if args.create_summary_md:
            write_catalog_summary_file(args.catalog_path, **args.create_summary_md_kwargs)
        step_progress.update(1)

        assert is_valid_catalog(args.catalog_path)
        step_progress.update(1)
