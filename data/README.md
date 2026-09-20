# Raw data inputs

Raw datasets are not distributed with this repository. This directory documents
the data sources and filename requirements needed to reconstruct the expected
layout. Provider licenses and access conditions apply to all downloaded data.

## Files read by the preprocessors

- the filtered feature-barcode matrix (`filtered_feature_bc_matrix.h5`);
- the annotation table (`metadata.tsv`);
- `spatial/tissue_positions_list.csv`;
- `spatial/scalefactors_json.json`;
- the high- and low-resolution tissue PNGs.

## DLPFC (12 slices)

The sample IDs are `151507`, `151508`, `151509`, `151510`, `151669`, `151670`,
`151671`, `151672`, `151673`, `151674`, `151675`, and `151676`. Obtain the
Visium data and the `layer_guess_reordered` annotations through spatialLIBD,
which distributes the data from Maynard et al.:

- Maynard et al., *Nature Neuroscience* (2021):
  <https://doi.org/10.1038/s41593-020-00787-0>
- spatialLIBD Bioconductor package:
  <https://bioconductor.org/packages/spatialLIBD>

Each slice must be placed at `data/DLPFC/<slice-id>/`. The annotation table is
named `metadata.tsv`; its first column contains spot barcodes and it includes
the `layer_guess_reordered` column used by the preprocessor.

## Human Breast Cancer (HBC)

The count matrix and spatial bundle are the official 10x Genomics Visium
sample `V1_Breast_Cancer_Block_A_Section_1`:

- <https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Breast_Cancer_Block_A_Section_1/V1_Breast_Cancer_Block_A_Section_1_filtered_feature_bc_matrix.h5>
- <https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Breast_Cancer_Block_A_Section_1/V1_Breast_Cancer_Block_A_Section_1_spatial.tar.gz>

Extract the spatial archive under `data/Human_Breast_Cancer/` and rename the
downloaded count matrix to
`data/Human_Breast_Cancer/filtered_feature_bc_matrix.h5`.

## Mouse Brain Sagittal Anterior (MBA)

The count matrix and spatial bundle are the official 10x Genomics Visium
sample `V1_Mouse_Brain_Sagittal_Anterior`:

- <https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5>
- <https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Mouse_Brain_Sagittal_Anterior/V1_Mouse_Brain_Sagittal_Anterior_spatial.tar.gz>

Extract the spatial archive under
`data/Mouse_Brain_Sagittal_Anterior_Section/` and rename the count matrix to
`Mouse_Brain_Sagittal_Anterior_Section_filtered_feature_bc_matrix.h5` in that
directory.

The local dataset identifier, directory name and count-file prefix are all
`Mouse_Brain_Sagittal_Anterior_Section`, and the local HDF5 also uses that
value in its root `library_ids` attribute. Only this naming metadata was
changed: the count, barcode and feature datasets are byte-for-byte unchanged.
