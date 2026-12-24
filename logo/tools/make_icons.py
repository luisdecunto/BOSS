"""python make_icons.py      square icons for the website (site/data/logos), cut from the logos of the tools in this folder. The OpenFOAM triangle is redrawn from its logo; FEniCSx and MFEM are square already."""
import os, re
from PIL import Image, ImageChops
H = os.path.dirname(os.path.abspath(__file__))+"/"; L = H+"../../site/data/logos/"; w = lambda im: (lambda b: (b.alpha_composite(im.convert("RGBA")), b.convert("RGB"))[1])(Image.new("RGBA", im.size, "white"))
def square(im):
    b = ImageChops.difference(im, Image.new("RGB", im.size, "white")).convert("L").point(lambda v: 255*(v > 12)).getbbox(); im = im.crop(b); n = max(im.size); o = Image.new("RGB", (n, n), "white"); o.paste(im, ((n-im.width)//2, (n-im.height)//2)); return o
im = lambda f: w(Image.open(H+f)); save = lambda i, k: (square(i).save(L+k+".webp", quality=95, method=6), print(k, square(i).size))
save(im("getfem.webp").crop((0, 0, 160, 159)), "getfem_icon"); save(im("precice.webp").crop((0, 0, 133, 148)), "precice_icon"); save(im("code_aster.png").crop((0, 0, 165, 69)), "code_aster_icon")
c = im("chrono.png"); c.paste("white", (88, 80, c.width, 165)); save(c, "chrono_icon")          # the ring without the name
t = open(H+"lammps.svg").read(); t = re.sub(r'width="398" height="100" viewBox="0 0 398 100"', 'width="72" height="72" viewBox="9 12 72 72"', t, count=1); open(L+"lammps_icon.svg", "w").write(t)
