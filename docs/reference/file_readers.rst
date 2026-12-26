File Readers
===========================

In the catalog import pipeline, we use ``InputReader`` objects to iterate through
the input files. This allows us to take in a variety of file formats, without having
to re-write the entire processing pipeline for each kind of file format we encounter.

For the curious, see the API documentation for 
:py:class:`hats_import.catalog.file_readers.InputReader`.

Index Readers
~~~~~~~~~~~~~~~~~~~~~~~~~~

If you have many small files (think 400k+ CSV files with a few rows each), you
may benefit from "index" file readers. These allow you to explicitly create 
batches for tasks by providing a set of index files, where each file is a 
text file that contains only paths to data files.

Benefits:

1. If you have 400k+ input files, you don't want to create 400k+ dask tasks
   to process these files.
2. If the files are very small, batching them in this way allows the import 
   process to *combine* several small files into a single chunk for processing.
   This will result in fewer intermediate files during the ``splitting`` stage.
3. If you have parquet files over a slow networked file system, we support
   pyarrow's readahead protocol through index readers.

Warnings:

1. If you have 20 dask workers in your pool, you may be tempted to create 
   20 index files. This is not always an efficient use of resources! 
   You'd be better served by 200 index files, so that:

   a. dask can spread the load if some lists of files take longer to process
      than others
   b. if the pipeline dies after successfully processing 15 lists, when you 
      retry the pipeline, you'll only be processing 5 lists with those same 20 
      workers and many workers will be sitting idle.


The ``read_index_file`` method is provided as a convenience to read these 
index files, and returns a list of paths to be read by your method.

.. code-block:: python

    def read(self, input_file, read_columns=None):
        file_paths = self.read_index_file(
            input_file=input_file, upath_kwargs=self.upath_kwargs, **self.kwargs
        )

Pandas vs Pyarrow
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``read`` method can either yield a ``pandas.DataFrame`` object or a ``pyarrow.Table``.
If yielding a pandas dataframe, note that further pipeline stages will convert 
into a ``pyarrow.Table`` anyway.

We provide alternative implementations of some common readers that will use pyarrow file
readers. This can be faster, as it avoids unneccessary conversion between table
formats, but you may encounter rougher edges. 

Iterate by Row Groups
~~~~~~~~~~~~~~~~~~~~~~~~~~

For Parquet files, both the ``ParquetPandasReader`` and ``ParquetPyarrowReader``
support reading by row groups, rather than by chunks of rows. This can be more
efficient if your Parquet files are already organized into row groups that are
suitable for your processing.

To enable this, set the ``iterate_by_row_groups`` parameter to ``True`` when
instantiating the reader. Then, when you call the ``read`` method, it will yield
dataframes or tables corresponding to each row group in the Parquet file.

.. code-block:: python

    args = ImportArguments(
        file_reader=ParquetPyarrowReader(iterate_by_row_groups=True),
        ...
    )

Nested and Tensor Columns
~~~~~~~~~~~~~~~~~~~~~~~~~~

Catalogs often carry more than one value per row: a light curve for each
object, or a small image cutout. For these to be recognised by
`nested-pandas <https://nested-pandas.readthedocs.io/en/latest/>`_ in the
imported catalog, the table yielded by your file reader must use the
corresponding Arrow types:

.. list-table::
   :header-rows: 1

   * - Column kind
     - Arrow type to yield
     - Detected by nested-pandas as
   * - Nested (e.g. a light curve: several aligned, variable-length
       subcolumns per row)
     - struct of lists, e.g.
       ``struct<mjd: list<double>, mag: list<double>>``
     - ``NestedDtype``, listed in ``nested_columns``
   * - Tensor (e.g. an image cutout: a fixed-shape array per row)
     - fixed-shape tensor extension type, e.g.
       ``extension<arrow.fixed_shape_tensor[value_type=float, shape=[5,5]]>``
     - ``TensorDtype``
   * - Fixed-length 1-D values (e.g. polynomial coefficients)
     - fixed-size list, e.g. ``fixed_size_list<double>[10]``
     - a plain pyarrow-backed column (neither nested nor tensor)

Yielding a ``pyarrow.Table`` is the most direct way to control these
types, as pyarrow tables pass through the pipeline unchanged.

Generating a nested column
^^^^^^^^^^^^^^^^^^^^^^^^^^

Build one list array per subcolumn (the lists in each row must all have
the same length, as they describe the same observations), then combine
them into a struct array:

.. code-block:: python

    import pyarrow as pa

    light_curve = pa.StructArray.from_arrays(
        [
            pa.array([[1.0, 2.0], [3.0]]),        # mjd, per object
            pa.array([[10.0, 11.0], [12.0]]),     # mag, per object
            pa.array([["g", "r"], ["g"]]),         # band, per object
        ],
        fields=[
            pa.field("mjd", pa.list_(pa.float64())),
            pa.field("mag", pa.list_(pa.float64())),
            pa.field("band", pa.list_(pa.string())),
        ],
    )

Note the struct-of-lists layout. The transposed list-of-structs layout
(``list<struct<mjd: double, mag: double>>``) is *not* equivalent on
disk: individual subcolumns such as ``lc.mjd`` cannot be loaded on
their own from a catalog stored that way. If your input data arrives
as a list of structs, convert it before yielding:

.. code-block:: python

    from nested_pandas.nestedframe.io import from_pyarrow

    table = pa.Table.from_pandas(
        from_pyarrow(table).to_pandas(), preserve_index=False
    ).replace_schema_metadata()

Generating a tensor column
^^^^^^^^^^^^^^^^^^^^^^^^^^

Every row must hold an array of the same shape and element type. From
a numpy array with one extra leading (row) dimension:

.. code-block:: python

    import numpy as np
    import pyarrow as pa

    cutouts = np.zeros((n_rows, 5, 5), dtype=np.float32)
    flux = pa.FixedShapeTensorArray.from_numpy_ndarray(cutouts)

Equivalently, ``pa.FixedShapeTensorArray.from_storage`` wraps a
fixed-size list array whose list size is the product of the tensor
shape, with ``pa.fixed_shape_tensor(pa.float32(), (5, 5))`` as the
tensor type. Do not yield the flattened fixed-size list on its own
unless you really want a plain list column: nested-pandas will not
detect it as a tensor, and the tensor shape is lost.

Putting it together in a reader
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    class LightCurveReader(InputReader):
        def read(self, input_file, read_columns=None):
            table = pa.table(
                {
                    "id": ids,
                    "ra": ras,
                    "dec": decs,
                    "lc": light_curve,   # struct of lists, as above
                    "flux": flux,        # fixed-shape tensor, as above
                }
            )
            if read_columns is not None:
                table = table.select(read_columns)
            yield table

Built-in readers
^^^^^^^^^^^^^^^^

- ``FitsReader`` converts multi-dimensional FITS columns for you. A
  column with one extra dimension becomes a fixed-size list. A column
  with two or more extra dimensions (e.g. a 5x5 cutout) becomes a
  fixed-shape tensor only when you pass ``flatten_tensors=False``;
  the default, ``flatten_tensors=True``, flattens it into a
  fixed-size list (25 values for a 5x5 cutout), which is not detected
  as a tensor column.

  .. code-block:: python

      args = ImportArguments(
          file_reader=FitsReader(flatten_tensors=False),
          ...
      )

- ``ParquetPyarrowReader`` and ``IndexedParquetReader`` preserve the
  types stored in the input files, so those files must already store
  nested columns as struct-of-lists and tensor columns as
  fixed-shape tensors.
- ``ParquetPandasReader`` reads through pandas, which converts a
  list-of-structs column into the struct-of-lists layout.

Checking the result
^^^^^^^^^^^^^^^^^^^

Before running a full import, check that nested-pandas detects your
columns as intended:

.. code-block:: python

    from nested_pandas.nestedframe.io import from_pyarrow

    table = next(MyReader().read("input_file"))
    frame = from_pyarrow(table)
    frame.nested_columns      # e.g. ["lc"]
    frame.get_subcolumns()    # e.g. ["lc.mjd", "lc.mag", "lc.band"]
    frame.dtypes              # "flux" should show tensor[float, (5, 5)]

After importing, the same check works on any partition file of the
catalog with ``nested_pandas.read_parquet``, including loading a
single nested subcolumn with ``columns=["lc.mjd"]``.

Built-in Classes and Functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: hats_import.catalog.file_readers

.. autosummary::
    :toctree: api/

    get_file_reader
    InputReader
    CsvReader
    CsvPyarrowReader
    IndexedCsvReader
    ParquetPandasReader
    ParquetPyarrowReader
    IndexedParquetReader 
    AstropyEcsvReader
    FitsReader

Defining your own class
~~~~~~~~~~~~~~~~~~~~~~~~~~

If you need to write your own input file reader, it should subclass ``InputReader``
and must provide a ``read`` method.

.. important::

   On the first pass through the data, we just need to read the RA and Dec columns, and so
   the ``read_columns`` value will be a list with just these two columns. You can use this 
   information to read less data, if possible given the file format.

You can either yield a ``pandas.DataFrame`` object or a ``pyarrow.Table``. If yielding
a pandas dataframe, note that further pipeline stages will convert into a ``pyarrow.Table`` 
anyway.

You must yield the result, and should utilize chunking to avoid memory issues.

Below is an ``InputReader`` implementation for the fictional Starr file format.
This showcases that the ``read`` method does all of the format-specific logic.

Here, we are even using some fictional shortcut to get the radec of rows in the table
when the ``read_columns`` are provided. This can potentially speed up early pipeline
execution by avoiding more expensive reads when they're not needed.

.. code-block:: python

    class StarrReader(InputReader):
        """Class for fictional Starr file format."""
        def __init__(self, chunksize=500_000, **kwargs):
            self.chunksize = chunksize
            self.kwargs = kwargs

        def read(self, input_file, read_columns=None):
            if read_columns:
               ## shortcut - just need positions
               starr_manifest = starr_io.read_manifest(input_file, **self.kwargs)
               ra_array, dec_array = starr_manifest.read_positions()
               yield pd.Dataframe({"ra" : ra_array, "dec" : dec_array})
            else:
               ## get all of the fields
               starr_file = starr_io.read_table(input_file, **self.kwargs)
               for smaller_table in starr_file.to_batches(max_chunksize=self.chunksize):
                  smaller_table = join_to_starr_data(smaller_table)
                  yield smaller_table.to_pandas()

And here we show how the custom reader would be instantiated and passed along
to the catalog import pipeline.

.. code-block:: python

    args = ImportArguments(
        ...
        ## Locates files like "/directory/to/files/**starr"
        input_path="/directory/to/files/",
        ## NB - you need the parens here!
        file_reader=StarrReader(),
    )

While this can provide self-service for importing new file formats, we're here
for you if this is all too much. :doc:`/guide/contact`.
