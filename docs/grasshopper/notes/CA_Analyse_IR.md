### Parameters

`parameters` holds EDT, T20, T30, C50, C80, D50, DRR, Ts, STI (with its modulation transfer index per band), G, SPL
and LF.

* G and SPL need a simulated response. SPL is the overall A-weighted sound pressure level, from the level the Source
  gives at 1 m.
* LF, the early lateral energy fraction, needs an ambisonic response.
* Each parameter carries the name of its scene and its pair, "source to receiver". Plot 2D uses them for its labels
  and titles.

### Time and frequency responses

* For an ambisonic response, both outputs show the W channel; for a binaural one, both ears (left, right).
* Right-click `time` to choose its scale. **dB** shows the level relative to the peak over the whole response, down to
  100 dB below it. **linear** shows the amplitude, and ends 5 % after the Schroeder curve has fallen 60 dB, where the
  amplitude is no longer visible.
* `frequency` runs from 20 Hz to 20 kHz, in dB relative to the peak.
* The parameters and the frequency response always use the whole response, whatever the scale of `time`.

### Numbering of sources and receivers

The component numbers sources and receivers in the order the responses arrive: the n-th distinct source is source n,
and the same goes for receivers. Filtering or reordering the list of responses renumbers the pairs. The dropdowns list
them as `n: name`.
