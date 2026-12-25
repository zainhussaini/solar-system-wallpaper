# SolarSystemWallpaper
Code to generate a solar system wallpaper with accurate scaling.

## Images
### Ultrawide 3440x1440

![ultrawide wallpaper](images/3440x1440.png)

### Dual monitor 1920x1080

Image 1| Image 2
:-------------------------:|:-------------------------:
![dual monitor 1](images/1920x1080_part1of2.png)| ![dual monitor 2](images/1920x1080_part2of2.png)

### Dual monitor 3840x2160

Image 1| Image 2
:-------------------------:|:-------------------------:
![dual monitor 1](images/3840x2160_part1of2.png)| ![dual monitor 2](images/3840x2160_part2of2.png)

## Features
Proportional scaling would not generate the most interesting wallpaper (take a look at [if the moon were only 1 pixel](https://joshworth.com/dev/pixelspace/pixelspace_solarsystem.html) to see what it would have to look like). Logarithmic scaling doesn't quite work since distance of 1 unit maps to 0, and distances less than 1 map to negative units which doesn't make sense for distances either. Instead a "root" scale was used instead which raises distance from the origin to an exponent less than 1, with the exponent chosen to fit everything nicely.

Horizontal scaling (along x-axis) shows the distance of planets from the sun. Vertical scaling (along y-axis) is used to show the distance of moons from the planet. This scale is also used for the planet and sun radii (if they were centered on the axis). Both axes share the sun's radius as a consistent scale anchor, and the sun's left edge and Neptune's right edge are symmetrically offset from the image borders by one sun radius.

The horizontal scale marks every `1 AU` with major ticks (sized to Earth's diameter) and `0.1 AU` sub-ticks from `0` to `10 AU`. The vertical scale marks every `1 R☉` (solar radius) with major ticks and `0.1 R☉` sub-ticks throughout. Axis and tick line widths scale with image height (using odd pixel widths for symmetry).

All radii use consistent volumetric mean radii from NASA/JPL in `data/planets.csv` and `data/moons.csv`.

The background stars are real stars from `data/stars.csv`, derived from [XHIP: An Extended Hipparcos Compilation](http://cdsarc.u-strasbg.fr/viz-bin/Cat?V/137D) (Anderson & Francis, 2012) via [`d3-celestial`'s `stars.8.json`](https://github.com/ofrohn/d3-celestial/blob/master/data/stars.8.json) (J2000 ecliptic coordinates within `±60°` latitude, down to magnitude `8.0`), projected through the same power-law scaling so their density still visualizes the compression along both axes. Stars are rendered with continuous magnitude-based sizes/brightness (with the limiting magnitude scaling with image area for larger displays and prints) and subtle B−V spectral color tints.
