"""Writing panoramas as PNG or JPEG with an sRGB profile and the GPano metadata 360-degree viewers read."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

from PIL import ImageCms, PngImagePlugin

from iris360.errors import InvalidRequestError

if TYPE_CHECKING:
    from PIL import Image

PNG: Final = (".png",)
JPEG: Final = (".jpg", ".jpeg")
MAX_JPEG_QUALITY: Final = 95
"""Pillow's highest useful JPEG quality; above it, files grow without a visible gain."""
XMP_KEY: Final = "XML:com.adobe.xmp"
SRGB: Final = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
GPANO: Final = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:GPano="http://ns.google.com/photos/1.0/panorama/">
   <GPano:ProjectionType>equirectangular</GPano:ProjectionType>
   <GPano:UsePanoramaViewer>True</GPano:UsePanoramaViewer>
   <GPano:FullPanoWidthPixels>{width}</GPano:FullPanoWidthPixels>
   <GPano:FullPanoHeightPixels>{height}</GPano:FullPanoHeightPixels>
   <GPano:CroppedAreaImageWidthPixels>{width}</GPano:CroppedAreaImageWidthPixels>
   <GPano:CroppedAreaImageHeightPixels>{height}</GPano:CroppedAreaImageHeightPixels>
   <GPano:CroppedAreaLeftPixels>0</GPano:CroppedAreaLeftPixels>
   <GPano:CroppedAreaTopPixels>0</GPano:CroppedAreaTopPixels>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""
"""Photo Sphere XMP: marks the file as a full equirectangular panorama for viewers that read it."""


def write_image(image: Image.Image, path: str | Path, *, quality: int | None = None, description: str = "") -> Path:
    """Write a panorama with an sRGB profile and GPano XMP.

    Args:
        image: The panorama.
        path: Target file; ``.png`` (default when there is no suffix), ``.jpg`` or ``.jpeg``. Parent folders are
            created.
        quality: JPEG quality from 1 to 95; required for JPEG, refused for PNG (which is lossless).
        description: Text stored in the file (PNG ``Description``, JPEG comment), for instance the prompt.

    Returns:
        The written path.

    Raises:
        InvalidRequestError: The suffix or the quality is not accepted.
    """
    target = Path(path) if Path(path).suffix else Path(path).with_suffix(".png")
    suffix = target.suffix.lower()
    if suffix not in PNG + JPEG:
        msg = f"a panorama is written as PNG or JPEG, not {suffix}"
        raise InvalidRequestError(msg)
    if suffix in JPEG and (quality is None or not 1 <= quality <= MAX_JPEG_QUALITY):
        msg = "a JPEG needs an explicit quality from 1 to 95; PNG is the default"
        raise InvalidRequestError(msg)
    if suffix in PNG and quality is not None:
        msg = "a quality belongs to a JPEG; PNG is lossless"
        raise InvalidRequestError(msg)
    target.parent.mkdir(parents=True, exist_ok=True)
    xmp = GPANO.format(width=image.width, height=image.height)
    if suffix in JPEG:
        comment = {"comment": description} if description else {}
        image.save(target, format="JPEG", quality=quality, icc_profile=SRGB, xmp=xmp.encode(), **comment)
        return target
    texts = PngImagePlugin.PngInfo()
    texts.add_itxt(XMP_KEY, xmp)
    if description:
        texts.add_itxt("Description", description)
    image.save(target, format="PNG", icc_profile=SRGB, pnginfo=texts)
    return target
