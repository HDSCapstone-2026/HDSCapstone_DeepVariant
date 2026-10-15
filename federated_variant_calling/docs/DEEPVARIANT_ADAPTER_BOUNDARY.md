# DeepVariant integration boundary

The smoke test intentionally federates a toy PyTorch checkpoint only. The
Flower-facing client/server orchestration depends on
`FederatedModelAdapter`, whose operations are `get_parameters`,
`set_parameters`, `train`, and `evaluate`.

The planned replacement is:

```text
Flower ClientApp (DeepVariant mode) -> DeepVariantFederatedAdapter -> local Nextflow round
```

`DeepVariantAdapter` will restore a local checkpoint, fine-tune against the
site's genomic files, extract an approved federatable update, and return only
parameters plus aggregate metrics. No Flower code should inspect BAMs,
truth files, or sample-level predictions.

The future site layout is:

```text
data/site_0/{bam,truth,reference}/
data/site_1/{bam,truth,reference}/
data/site_2/{bam,truth,reference}/
```

The synthetic matrices in this harness are infrastructure fixtures and do not
represent genomic biology.
