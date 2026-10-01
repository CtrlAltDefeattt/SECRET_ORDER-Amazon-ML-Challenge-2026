# Fitted model bundle

The source files and methodology are already in this private repository. The fitted LightGBM model files and a PDF copy of the report are in the local `SECRET_ORDER_models_and_pdf.zip` bundle. The bundle is **18,334,345 bytes** and its SHA-256 is:

`e563360e250419c73e9d3d74c643cb55db5e5ba14ff94b858bf7c6a04bb26548`

Upload the bundle once to the **root of this private repository** using GitHub's **Add file → Upload files** page, then commit it to `main`. The bundle is below GitHub's browser upload limit. It contains the directory `code/business_entity_resolution/models/` and `SECRET_ORDER_Methodology.pdf`.

After cloning or downloading the repository, extract it at the repository root before running inference:

```bash
python -m zipfile -e SECRET_ORDER_models_and_pdf.zip .
```

The challenge dataset and large submission TSVs are intentionally not included in this GitHub repository. Their hashes are listed in `output/README.md`; the verified challenge submission ZIP remains in the local project workspace.

