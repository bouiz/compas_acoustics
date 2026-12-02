### Reading the colour bar

The component draws a 4 m long colour bar in the plane of the map, centred along its right edge: as seen in the Top
view or, for a wall, from the side its normal points to.

* The title is `dB(A)` or, for one band, for example `SPL 500 Hz [dB]`. Both ends are labelled to 0.1 dB, more finely
  if the scale is under about 0.5 dB, with round steps in between.
* An end that levels go past reads `<=` or `>=`: with a fixed `range`, or `<=` with points that no energy reaches.
* If all levels are equal, there is a single box with one number.
* A grey box labelled "outside" appears if parts of the map are outside the room or inside an obstacle.
* If the ends of `range` are equal or not finite, the component warns and uses the lowest and highest level instead.

Changing the band or the range updates the bar without a new run. The Preview button shows or hides the map and the
bar together.
