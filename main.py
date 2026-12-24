#!/usr/bin/env python3

import pandas as pd
import numpy as np
from PIL import Image, ImageDraw


class WallpaperImage:
    """ WallpaperImage focuses on creating the image itself, with ease-of-use functions """

    def __init__(self, image_width, image_height, background_color, draw_color):
        """Initializer creates empty image of dimensions filled with background_color.

        Inputs:
            image_width - width of image in pixels
            image_height - height of image in pixels
            background_color - tuple of RGB values for background color (range 0 to 256)
            draw_color - tuple of RGB values for any shapes drawn (range 0 to 256)
        """
        self.image_width = image_width
        self.image_height = image_height
        self.background_color = background_color
        self.draw_color = draw_color
        self.image = Image.new('RGBA', (image_width, image_height), background_color)

    def add_stars(self, stars):
        scale = self.image_height / 1440.0
        base = np.array(self.image, dtype=np.float32)

        for px, py, mag, bv in stars:
            if not (0 <= px < self.image_width and 0 <= py < self.image_height):
                continue

            # Subtle B-V spectral tint (blue-white -> white -> warm amber)
            t_bv = max(0.0, min(1.0, (bv + 0.3) / 1.8))
            cr = min(255.0, max(0.0, 255.0 * (0.82 + 0.18 * t_bv)))
            cg = min(255.0, max(0.0, 255.0 * (0.90 + 0.08 * (1.0 - abs(t_bv - 0.35) * 2.0))))
            cb = min(255.0, max(0.0, 255.0 * (1.00 - 0.25 * t_bv)))

            # Continuous radius and brightness from apparent magnitude (Sirius -1.44 to catalog limit 8.0)
            t_mag = max(0.0, min(1.0, (8.0 - mag) / 9.44))
            r_px = (0.35 + 2.25 * (t_mag ** 1.65)) * scale
            alpha = 0.28 + 0.72 * (t_mag ** 1.05)

            x0 = max(0, int(np.floor(px - r_px - 0.5)))
            x1 = min(self.image_width, int(np.ceil(px + r_px + 0.5)) + 1)
            y0 = max(0, int(np.floor(py - r_px - 0.5)))
            y1 = min(self.image_height, int(np.ceil(py + r_px + 0.5)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            ys = np.arange(y0, y1, dtype=np.float32)[:, None] - py
            xs = np.arange(x0, x1, dtype=np.float32)[None, :] - px
            dist = np.hypot(xs, ys)
            cov = np.clip(r_px + 0.5 - dist, 0.0, 1.0) * alpha

            region = base[y0:y1, x0:x1, :3]
            inv = 1.0 - cov[..., None]
            region[..., 0] = region[..., 0] * inv[..., 0] + cr * cov
            region[..., 1] = region[..., 1] * inv[..., 0] + cg * cov
            region[..., 2] = region[..., 2] * inv[..., 0] + cb * cov

        self.image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), 'RGBA')

    def draw_circle(self, pixel_x, pixel_y, pixel_r):
        antialias_scale = 8

        # round each to nearest int
        pixel_x = int(pixel_x + 0.5)
        pixel_y = int(pixel_y + 0.5)
        pixel_r = int(pixel_r + 0.5)

        size = 2*pixel_r + 1
        upscale_size = size*antialias_scale
        mask = Image.new('RGBA', (upscale_size, upscale_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(mask)
        bound = (0, 0, upscale_size - 1, upscale_size - 1)
        draw.ellipse(bound, fill=self.draw_color, outline=self.background_color)
        mask = mask.resize((size, size), Image.Resampling.LANCZOS)

        bound = (
            pixel_x - pixel_r,
            pixel_y - pixel_r,
            pixel_x + pixel_r + 1,
            pixel_y + pixel_r + 1)
        self.image.paste(mask, box=bound, mask=mask)

    def draw_empty_circle(self, pixel_x, pixel_y, pixel_r, thickness):
        antialias_scale = 8

        # round each to nearest int
        pixel_x = int(pixel_x + 0.5)
        pixel_y = int(pixel_y + 0.5)
        pixel_r = int(pixel_r + 0.5)

        size = 2*pixel_r + 1
        upscale_size = size*antialias_scale
        mask = Image.new('RGBA', (upscale_size, upscale_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(mask)
        bound = (0, 0, upscale_size - 1, upscale_size - 1)
        draw.ellipse(bound, fill=self.draw_color, outline=self.background_color)
        pad = round(antialias_scale*thickness)
        bound = (
            pad,
            pad,
            upscale_size - 1 - pad,
            upscale_size - 1 - pad)
        draw.ellipse(bound, fill=(0, 0, 0, 0), outline=(0, 0, 0, 0))
        mask = mask.resize((size, size), Image.Resampling.LANCZOS)

        bound = (
            pixel_x - pixel_r,
            pixel_y - pixel_r,
            pixel_x + pixel_r + 1,
            pixel_y + pixel_r + 1)
        self.image.paste(mask, box=bound, mask=mask)

    def draw_scale_horizontal(self, major_pixels_x, minor_pixels_x, height_minor, height_major,
                              axis_color=(255, 255, 255, 128), minor_color=(255, 255, 255, 85)):
        overlay = Image.new('RGBA', (self.image_width, self.image_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        line_width = max(1, 2 * round((self.image_height / 1440 - 1) / 2) + 1)
        cy = self.image_height // 2
        half_minor = round(height_minor / 2)
        half_major = round(height_major / 2)
        for pixel_x in minor_pixels_x:
            tx = int(pixel_x + 0.5)
            draw.line((tx, cy - half_minor, tx, cy + half_minor), fill=minor_color, width=line_width)
        for pixel_x in major_pixels_x:
            tx = int(pixel_x + 0.5)
            draw.line((tx, cy - half_major, tx, cy + half_major), fill=axis_color, width=line_width)
        draw.line((0, cy, self.image_width - 1, cy), fill=axis_color, width=line_width)
        self.image = Image.alpha_composite(self.image, overlay)

    def draw_scale_vertical(self, pixel_x, pixels_y, height_ones, height_tens,
                            axis_color=(255, 255, 255, 128), minor_color=(255, 255, 255, 85)):
        overlay = Image.new('RGBA', (self.image_width, self.image_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        line_width = max(1, 2 * round((self.image_height / 1440 - 1) / 2) + 1)
        cx = int(pixel_x + 0.5)
        cy = self.image_height // 2
        for i, pixel_y in enumerate(pixels_y):
            is_major = i%10 == 0
            half = round((height_tens if is_major else height_ones) / 2)
            color = axis_color if is_major else minor_color
            ty = int(pixel_y + 0.5)
            offsets = (0,) if ty == 0 else (ty, -ty)
            for offset in offsets:
                draw.line((cx - half, cy + offset, cx + half, cy + offset), fill=color, width=line_width)
        draw.line((cx, 0, cx, self.image_height - 1), fill=axis_color, width=line_width)
        self.image = Image.alpha_composite(self.image, overlay)

    def show(self):
        self.image.show()

    def save(self, monitors=1):
        """monitors is number of horizontal equal size/resolution monitors"""
        assert self.image.width % monitors == 0

        if monitors < 1:
            raise Exception("invalid number of monitors")

        if monitors == 1:
            self.image.save(f'images/{self.image.width}x{self.image.height}.png')
        else:
            for i in range(monitors):
                image_part = self.image.crop((
                    self.image.width*i//monitors, 0,
                    self.image.width*(i+1)//monitors, self.image.height))
                image_part.save(f'images/{self.image.width//monitors}x{self.image.height}_part{i+1}of{monitors}.png')


class CoordinateMapper:
    """Calculates conversion between pixel coordinates and real coordinates"""

    def __init__(self, px0, py0):
        """px0 is pixel corresponding to 0 actual x location, similar for py0"""
        self.dx = px0
        self.sx = None
        self.ex = None
        self.dy = py0
        self.sy = None
        self.ey = None

    def is_ready(self):
        for param in [self.dx, self.sx, self.ex, self.dy, self.sy, self.ey]:
            if param is None:
                return False
        return True

    def calc_x(self, px1, ax1, px2, ax2):
        """Calculates x scaling with two pairs of pixel values and actual values"""
        if ax1 <= 0 or ax2 <= 0 or ax1 == ax2:
            raise Exception("Use distinct positive ax1 and ax2 values for calc_x")
        if px1 <= self.dx or px2 <= self.dx:
            raise Exception("Use px1 and px2 greater than dx for calc_x")

        self.ex = np.log((px2 - self.dx) / (px1 - self.dx)) / np.log(ax2 / ax1)
        self.sx = (px1 - self.dx) / np.power(ax1, self.ex)

    def calc_y(self, py1, ay1, py2, ay2):
        """Calculates y scaling with two pairs of pixel values and actual values."""
        if ay1 <= 0 or ay2 <= 0 or ay1 == ay2:
            raise Exception("Use distinct positive ay1 and ay2 values for calc_y")
        if py1 <= self.dy or py2 <= self.dy:
            raise Exception("Use py1 and py2 greater than dy for calc_y")

        self.ey = np.log((py2 - self.dy) / (py1 - self.dy)) / np.log(ay2 / ay1)
        self.sy = (py1 - self.dy) / np.power(ay1, self.ey)

    def pixel_to_real(self, px, py, pr):
        if not self.is_ready():
            raise Exception("pixel_to_real called without setting every parameter")

        if px >= self.dx:
            ax = np.power((px - self.dx)/self.sx, 1/self.ex)
        else:
            ax = -np.power((self.dx - px)/self.sx, 1/self.ex)

        if py >= self.dy:
            ay = np.power((py - self.dy)/self.sy, 1/self.ey)
        else:
            ay = -np.power((self.dy - py)/self.sy, 1/self.ey)

        ar = np.power(pr/self.sy, 1/self.ey)
        return (ax, ay, ar)

    def real_to_pixel(self, ax, ay, ar):
        if not self.is_ready():
            raise Exception("pixel_to_real called without setting every parameter")

        if ax >= 0:
            px = self.dx + self.sx*np.power(ax, self.ex)
        else:
            px = self.dx - self.sx*np.power(-ax, self.ex)

        if ay >= 0:
            py = self.dy + self.sy*np.power(ay, self.ey)
        else:
            py = self.dy - self.sy*np.power(-ay, self.ey)

        pr = self.sy*np.power(ar, self.ey)
        return (px, py, pr)


def load_data():
    # parse csv files
    df_planets = pd.read_csv('data/planets.csv')
    df_moons = pd.read_csv('data/moons.csv')

    df_planets.set_index("PLANET", inplace=True)
    df_moons.set_index("MOON", inplace=True)

    # list of tuples: (location x, location y, radius, solid)
    circles = []

    for index, row in df_planets.iterrows():
        location_x = row["DIST FROM SUN (km)"]
        location_y = 0
        radius = row["RADIUS (km)"]
        solid = index in ("Mercury", "Venus", "Earth", "Mars")
        circles.append((location_x, location_y, radius, solid))

    for index, row in df_moons.iterrows():
        location_x = df_planets["DIST FROM SUN (km)"][row["PLANET"]]
        location_y = row["DIST FROM PLANET (km)"]
        radius = row["RADIUS (km)"]
        solid = True
        circles.append((location_x, location_y, radius, solid))

    return df_planets, df_moons, circles

def generate_wallpaper(width, height):
    """When wide is set to True, the x axis scaling uses sun radius as well"""
    # TODO: add checks to make sure nothing overlaps with set parameters
    # all of these are in pixels
    SUN_R = height/6 # radius of sun
    MARGIN_X = SUN_R # horizontal margin from image borders to Sun's left edge and Neptune's right edge
    SUN_CENTER_X = MARGIN_X + SUN_R
    IAPETUS_Y = height*5/12 # distance of iapetus (furthest moon) along y axis of image from center
    EMPTY_CIRCLE_THICKNESS = height/120

    background_color = (1, 28, 44)
    draw_color = (249, 123, 35)

    """ load data """
    df_planets, df_moons, circles = load_data()


    """ initialize mapper """
    mapper = CoordinateMapper(SUN_CENTER_X, height/2)

    mapper.calc_y(
        height/2 + SUN_R, df_planets["RADIUS (km)"]["Sun"],
        height/2 + IAPETUS_Y, df_moons["DIST FROM PLANET (km)"]["Iapetus"])

    # tick sizes in pixels derived from Earth's rendered radius (minor = half of major)
    earth_pr = mapper.sy * np.power(df_planets["RADIUS (km)"]["Earth"], mapper.ey)
    X_TICKS_HEIGHT_ONES = earth_pr
    X_TICKS_HEIGHT_TENS = earth_pr * 2
    Y_TICKS_HEIGHT_ONES = earth_pr
    Y_TICKS_HEIGHT_TENS = earth_pr * 2

    neptune_pr = mapper.sy * np.power(df_planets["RADIUS (km)"]["Neptune"], mapper.ey)
    neptune_center_x = width - MARGIN_X - neptune_pr

    mapper.calc_x(
        SUN_CENTER_X + SUN_R, df_planets["RADIUS (km)"]["Sun"],
        neptune_center_x, df_planets["DIST FROM SUN (km)"]["Neptune"])
    # use same scaling as x axis
    # mapper.calc_y(
    #     height/2 + SUN_R + MERCURY_X, df_planets["DIST FROM SUN (km)"]["Mercury"],
    #     height/2 + SUN_R + NEPTUNE_X, df_planets["DIST FROM SUN (km)"]["Neptune"])

    """ make image """
    image = WallpaperImage(width, height, background_color, draw_color)

    # draw real ecliptic stars distorted by the same power-law scale
    # Scale limiting magnitude with image area so larger resolutions / prints reveal fainter stars
    LAT_MAX = 60.0 # degrees above/below the ecliptic plane
    mag_limit = min(8.0, 6.0 + 1.45 * np.log10((width * height) / (3440 * 1440)))
    df_stars = pd.read_csv('data/stars.csv')
    axmin, aymin, _ = mapper.pixel_to_real(0, 0, 0)
    axmax, aymax, _ = mapper.pixel_to_real(width, height, 0)
    stars = []
    for lon, lat, mag, bv in zip(
            df_stars["ECL_LON (deg)"],
            df_stars["ECL_LAT (deg)"],
            df_stars["MAG"],
            df_stars["BV"]):
        if abs(lat) > LAT_MAX or mag > mag_limit:
            continue
        ax = axmin + (lon / 360.0) * (axmax - axmin)
        ay = -(lat / LAT_MAX) * aymax # north (+lat) points upward
        px, py, _ = mapper.real_to_pixel(ax, ay, 0)
        stars.append((px, py, mag, bv))
    image.add_stars(stars)

    # draw planets + moons
    for ax, ay, ar, solid in circles:
        px, py, pr = mapper.real_to_pixel(ax, ay, ar)
        if solid:
            image.draw_circle(px, py, pr)
        else:
            image.draw_empty_circle(px, py, pr, EMPTY_CIRCLE_THICKNESS)

    # draw horizontal scale (1 AU major ticks; 0.1 AU sub-ticks from 0 to 10 AU)
    AU_KM = 149597870.7
    SUBTICK_MAX_AU = 10
    max_ax = mapper.pixel_to_real(width, mapper.dy, 0)[0]
    max_au = max_ax / AU_KM
    minor_axs = [i * 0.1 * AU_KM for i in range(int(min(max_au, SUBTICK_MAX_AU) * 10) + 1) if i % 10 != 0 and i * 0.1 < max_au]
    major_axs = np.arange(0, max_au, 1.0) * AU_KM
    minor_pxs = [mapper.real_to_pixel(ax, 0, 0)[0] for ax in minor_axs]
    major_pxs = [mapper.real_to_pixel(ax, 0, 0)[0] for ax in major_axs]
    image.draw_scale_horizontal(major_pxs, minor_pxs, X_TICKS_HEIGHT_ONES, X_TICKS_HEIGHT_TENS)

    # draw vertical scale (1 R_sun major ticks; 0.1 R_sun sub-ticks throughout)
    SUN_R_KM = df_planets["RADIUS (km)"]["Sun"]
    max_ay = mapper.pixel_to_real(mapper.dx, height, 0)[1]
    ays = np.arange(0, max_ay / SUN_R_KM, 0.1) * SUN_R_KM
    pys = [mapper.real_to_pixel(0, ay, 0)[1] - height/2 for ay in ays]
    image.draw_scale_vertical(mapper.dx, pys, Y_TICKS_HEIGHT_ONES, Y_TICKS_HEIGHT_TENS)

    return image


def clear_pngs():
    import os

    images_directory = os.path.join(os.path.abspath(os.getcwd()), "images")
    print(f"Are you sure you want to delete all files that end with .png in {images_directory}?")
    if not input('Select yes/No: ').lower().startswith("y"):
        print("Not deleting any files")
        return

    for item in os.listdir(images_directory):
        if item.endswith(".png"):
            item = os.path.join(images_directory, item)
            print(f"Deleting {item}")
            os.remove(item)


if __name__ == "__main__":
    # Dangerous, use only for development
    # clear_pngs()

    generate_wallpaper(3440, 1440).save()
    generate_wallpaper(2*1920, 1080).save(monitors=2)
    generate_wallpaper(2*3840, 2160).save(monitors=2)
