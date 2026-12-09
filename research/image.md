# Image decoding and preprocessing

Use the `image` crate to decode images and store RGB buffers. For files and encoded bytes, read the orientation first. Decode the image, apply the orientation, then convert it to RGB8. Compare a JPEG with EXIF Orientation 6 against the Python reference. Treat already oriented RGB buffers as ready for preprocessing. [Image orientation API](https://docs.rs/image/0.25.10/image/enum.DynamicImage.html#method.apply_orientation) · [Pillow EXIF transpose](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose)

Keep signed crop coordinates so boards that extend beyond the image keep their black padding. Use ties-to-even rounding for the crop boundaries. The letterbox anchors the image at the top left and uses the original square side to restore locator coordinates. Keep the Python layout and float32 normalization order. [Python preprocessing](../python/src/chessimg2pos/v2/preprocess.py) · [Pillow crop](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.crop)

`FilterType::Triangle` is a candidate for resize. Pillow quantizes coefficients for RGB8 and rounds after each pass. The `image` crate computes weights and intermediate samples in float32.

Compare an odd-sized downscale and a crop with black borders. If the results differ beyond the agreed tolerance, reproduce Pillow's separable resize in the preprocessing module. [Pillow resampling source](https://github.com/python-pillow/Pillow/blob/12.2.0/src/libImaging/Resample.c) · [Image resampling source](https://docs.rs/image/0.25.10/src/image/imageops/sample.rs.html)

Use an inverse homography that maps output pixel centers to the source quadrilateral. Pillow evaluates each destination pixel at `(x + 0.5, y + 0.5)`. Its bilinear sampler rejects coordinates outside the source, then shifts by half a pixel before interpolation. Preserve the pre-downscale step for large boards. Check skewed and out-of-image quadrilaterals as well as a nearly aligned board. [Pillow geometry source](https://github.com/python-pillow/Pillow/blob/12.2.0/src/libImaging/Geometry.c) · [Python preprocessing](../python/src/chessimg2pos/v2/preprocess.py)
