# Research data

The project retains separate acquisition paths for the original HAM10000 data and the labeled BCN20000 training partition. `tools/download_ham10000.py` retrieves HAM10000 metadata from Harvard Dataverse and its matching JPEGs from the documented ISIC Archive bucket. `tools/download_bcn20000.py` obtains the official BCN20000 training CSV and image archive from Figshare, checks the published MD5, extracts the 12,413 labeled images, and writes `ATTRIBUTION.json`.

HAM10000 contains 10,015 images across seven categories and is licensed CC BY-NC 4.0. BCN20000 contains 12,413 labeled training images across eight diagnostic categories and is licensed CC BY 4.0. The BCN20000 official test partition has no released diagnosis labels and is not scored. The combined model maps BCN20000 `AK` into the broader HAM10000 `akiec` category and adds SCC as an eighth output.

The combined training pipeline checks SHA-256 byte-identical images, removes duplicates and conflicting duplicate-label rows, prefixes lesion identifiers by source, and keeps all images of one lesion in one split. This exact-hash check does not guarantee that all visually near-identical images have been identified. See `docs-sources.md` and `results/expanded/training_report.md` for data citations, measured metrics, split summaries, and scope limitations.

Raw images are intentionally excluded from Git, the Docker context, and the downloadable project archive. The non-raw grouped-split manifests and source attribution files are included so the training protocol is inspectable. Use all data only in accordance with the relevant licenses. Because the combined corpus includes HAM10000, the project retains its non-commercial-use boundary.

Sources: [Harvard Dataverse HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T), [HAM10000 paper](https://www.nature.com/articles/sdata2018161), [BCN20000 paper](https://www.nature.com/articles/s41597-024-03387-w), and [official BCN20000 Figshare record](https://api.figshare.com/v2/articles/24140028).
