# Licenses and material of others

**Our own part.** The original code is under the MIT License. The documents and the protocol copies are under CC BY 4.0, as far as the authors hold the rights (`LICENSE`). The files of the separate data record have their own license note there.

**Material of others** keeps its own terms:

| Item | Terms found | In this package |
|---|---|---|
| CBIS-DDSM, The Cancer Imaging Archive, https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY | CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/), with the usage policy of the archive (https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/) | no image and no derived file. The data record holds files made from it, with running numbers in place of the dataset's identifiers |
| BUSI (Al-Dhabyani et al., 2020) | the article is CC BY 4.0. We found no license or terms for the data on the page of the dataset's authors | no file that we derived from the BUSI images, because we could not establish the terms of use of the data. One script holds a published list of BUSI image numbers (next row) |
| List of duplicate image pairs in BUSI: A. Pawłowska, P. Karwat, N. Żołek, Letter to the Editor. Re: "[Dataset of breast ultrasound images by W. Al-Dhabyani, M. Gomaa, H. Khaled & A. Fahmy, Data in Brief, 2020, 28, 104863]", Data in Brief 48 (2023) 109247, https://doi.org/10.1016/j.dib.2023.109247, Appendix B, Table B1 | CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) | in `code/breast_fusion/scripts/audit_busi_duplicates.py`, lines 31 to 62. Copyright 2023 The Author(s). Pair identifiers transcribed in the published order and reformatted as a Python string. The identifiers are unchanged. This part stays under CC BY 4.0; the MIT License does not cover it |
| BUS-BRA (Zenodo record 8231412) | CC BY 4.0 | no image and no derived file. The data record holds files made from it, with credit |
| ImageNet-pretrained starting weights | the terms of access of ImageNet limit the images to non-commercial research and education. They do not address trained models | no weights |
| Swin-T weights (timm, `swin_tiny_patch4_window7_224.ms_in22k_ft_in1k`) | MIT on the model card | not included; downloaded at run time |
| MobileNetV3-Large weights (torchvision, `IMAGENET1K_V2`) | torchvision says that pretrained models may have terms that come from their training data | not included; downloaded at run time |
| Python packages in `requirements.txt` | the license of each package | not included; installed by the user |

**Methods adapted from published work.** The fusion rule in `code/breast_fusion/src/models/evidential_fusion.py` adapts the methods that its header names: evidential deep learning (Sensoy et al., 2018), trusted multi-view classification (Han et al., 2022) and contextual discounting (Huang, Denœux et al., 2022 and 2024). Its averaging step follows Murphy (2000). The trusted multi-view model in `code/breast_fusion/src/models/baselines/fusion_baselines.py` is based on Han et al. (2022).

**Copied code.** The first author states that the code is their own and contains no third-party code. A text search of this package found one copied table, which is listed above, and no license header or attribution note for copied third-party code. Such a search cannot rule out other copied parts.

The statements in the column "Terms found" are what we read. They are not legal advice.
