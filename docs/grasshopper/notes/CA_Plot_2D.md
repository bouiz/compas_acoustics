### Comparing results

Plot 2D draws all its inputs of one parameter in one chart, for example several source-receiver pairs, or the same
pair in several scenes.

* The legend names each line by what differs: the scene, the pair or both. Plot 2D numbers the lines that nothing
  tells apart. The title shows what the lines have in common. Name the scenes you want to compare: Plot 2D numbers
  scenes without names. The outputs of Analyse Impulse Response do not have the scene and pair in their titles; Plot 2D adds
  them.
* With several lines, the legend also gives each line's overall value, and pointing at a band shows the name and value
  of each line. The legend counts the labels that do not fit, for example "+3 more".
* Time and frequency responses on different grids stay in separate charts.
* A band without a value leaves a gap in its line.
* STI and LF always run from 0 to 1, and D50 from 0 to 100 %. An impulse response in dB runs from its floor to its
  peak, for example -100 to 0 dB. Other charts leave space where values come close to the top or bottom of the axis;
  reverberation times start at 0.

### Choosing a parameter

* The **Select parameter** dropdown starts on T30. It offers All, and each parameter by name: EDT, T20, T30, C50, C80,
  D50, DRR, Ts, STI, G, SPL and LF. The open menu gives each its title, for example T30 (Reverberation Time), and a
  sentence beside the dropdown says what the chosen parameter is.
* The dropdown lists only the parameters connected, so it offers no LF for a response that is not ambisonic.
* Plot 2D charts time and frequency responses whatever you choose. With only those connected, the dropdown rests.

### Reading the charts

* The colours repeat after ten lines.
* Time and frequency responses of different lengths or sampling rates get separate charts, each titled with its
  scene.
* Drag the corner to resize, and hover over a chart to read its values. **Save** writes the charts as a PNG image.
