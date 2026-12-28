# Image Denoiser

**Research demo · Experimental** · Source under review

Study an illustrative denoising pipeline with lightweight U-Net-style blocks and JSON image fixtures.

[Current scope](docs/STATUS.md) · [Security](SECURITY.md) · [Contributing](CONTRIBUTING.md)

## Try a small example

Start with [`denoisy_image/domain/models/unet.py`](denoisy_image/domain/models/unet.py).

Read the affine blocks and the [JSON image format](PIL/__init__.py). Use a tiny fixture to compare input and output. This exercise does not establish denoising quality on real photographs.

## Scope and data

This teaching example uses local stand-ins for torch and PIL. Its miniature network uses affine blocks and its sample image format is JSON.

Use fictional inputs in a separate workspace. Keep credentials, personal data, exports and backups outside the checkout.

## Check the source

Use a dedicated Python environment that meets the [project requirements](pyproject.toml). Install the Python `build` frontend in that environment before building a wheel. Start in a clean checkout at the repository root.

```sh
python -m build --wheel
```

Use an isolated environment so that the local teaching modules cannot shadow external packages in another project.

These checks cover selected components. See [validation boundaries](docs/STATUS.md) before using the results to assess a release.

## License

[Source-available evaluation](LICENSE) applies to the original project material. Third-party components retain their own terms.
