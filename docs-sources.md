# Dataset sources and evidence

## HAM10000

HAM10000 contains 10,015 dermatoscopic images and seven labels for common pigmented lesions. Multiple images can belong to one lesion, so all partitions must be grouped by `lesion_id`. The source is licensed CC BY-NC 4.0; attribution and non-commercial restrictions apply to the images and their permitted uses. This dataset does not represent every skin lesion type or arbitrary phone photographs.

- Harvard Dataverse record: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
- Primary dataset paper: https://www.nature.com/articles/sdata2018161
- DOI: https://doi.org/10.7910/DVN/DBW86T

## BCN20000

BCN20000 contains 18,946 dermoscopic images from 5,583 lesions acquired at Hospital Clínic de Barcelona from 2010–2016. The public labeled training partition contains 12,413 images across eight categories. Its 6,533-image test partition has no released diagnosis labels and is not used here for scoring. The eight categories are nevus, melanoma, basal cell carcinoma, seborrheic keratosis, actinic keratosis, squamous cell carcinoma, dermatofibroma, and vascular lesion. The data records are CC BY 4.0. BCN20000 includes challenging lesion locations and appearances, but remains a dermoscopic dataset rather than a collection of arbitrary consumer photographs.

For a shared eight-class output, BCN20000 `AK` maps to the combined HAM10000 `akiec` category; this is a coarse harmonization, not a claim that the original diagnoses are identical. BCN20000 adds `scc`, which is absent from HAM10000. The grouped evaluation reports HAM10000 and BCN20000 test performance separately as well as together.

- Primary data paper: https://www.nature.com/articles/s41597-024-03387-w
- ISIC Archive collection: https://api.isic-archive.com/collections/249/
- Figshare record and files: https://api.figshare.com/v2/articles/24140028
- DOI: https://doi.org/10.6084/m9.figshare.24140028.v1

## ISIC overlaps and reuse

The ISIC 2019 training set includes data sources from HAM10000, BCN20000, and MSK. The 2018 challenge training data is HAM10000. Treating an ISIC mirror as a separate dataset can therefore duplicate images and lesions. This project combines the original HAM10000 data with BCN20000's labeled training partition, not the overlapping ISIC 2019 aggregate. The combined workflow checks exact SHA-256 duplicates, prefixes lesion identifiers by source, and groups each source-specific lesion before splitting. Exact hashes do not detect every visually near-identical image.

- Official ISIC challenge data: https://challenge.isic-archive.com/data/
- Cassidy et al., dataset overlap and challenge sources: https://pmc.ncbi.nlm.nih.gov/articles/PMC7150512/
- Official ISIC Archive terms: https://www.isic-archive.com/terms-conditions

## Generalization and scope

Published analyses describe differences across dermoscopic sources in devices, image processing, skin sites, and populations. A mixed-source test score is not proof of performance on unrepresented devices, populations, clinical photos, or phone photos. The official BCN20000 test set also contains an unknown class but does not release its diagnoses; this model is not trained or externally validated as an OOD detector. Keep class-wise metrics and the source-specific test results visible, and interpret softmax values as model scores rather than clinical probabilities.

- Fogelberg et al., domain shifts in dermoscopic datasets: https://arxiv.org/html/2304.06968
- BCN20000 paper, methodology and test-set unknown class: https://pmc.ncbi.nlm.nih.gov/articles/PMC11183228/

## Flower

The existing Flower artifacts use the project's simulated client partitions. They are retained as a separate research experiment and should not be confused with training the expanded centralized models.

- Flower strategy documentation: https://flower.ai/docs/framework/how-to-use-strategies.html
- Flower PyTorch quickstart: https://flower.ai/docs/framework/tutorial-quickstart-pytorch.html

## PAD-UFES-20 clinical smartphone-photo dataset

PAD-UFES-20 is a verified candidate for a distinct clinical-photo model or test track. Its authors describe 2,298 smartphone photographs from 1,373 patients and 1,641 lesions; the source metadata links images with patient and lesion IDs. The paper reports six harmonized diagnosis classes: BCC, SCC, actinic keratosis (ACK), seborrheic keratosis (SEK), melanoma (MEL), and nevus (NEV). All BCC, SCC, and MEL cases are biopsy-proven, while the remaining categories can include dermatologist-consensus diagnoses; 58.4% of the dataset is biopsy-proven overall. The official Mendeley record specifies CC BY 4.0, so attribution and license terms must be retained.

PAD-UFES-20 is not included in the current dermoscopy run. Its smartphone photos are a different imaging domain and its six categories do not map one-to-one to the eight dermoscopic output categories. Any future use should keep all records from a patient together across splits, reconcile lesion/image identifiers, deduplicate against other sources, and report smartphone-photo performance separately. The paper reports 1,641 lesions while the ISIC collection page gives 1,891 specified lesions; do not use the collection's lesion count as a substitute without resolving that metadata discrepancy.

- Primary data descriptor: https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321/
- Official Mendeley Data record, including CC BY 4.0: https://data.mendeley.com/datasets/zr7vgbcyr2/1
- ISIC Archive collection: https://api.isic-archive.com/collections/406/
- arXiv paper copy: https://arxiv.org/abs/2007.00478
