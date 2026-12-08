Auralise first brings every anechoic sound to the same integrated loudness, -23 LKFS (ITU-R BS.1770-4), whatever the
level setting, so that the level differences between sources come from the simulation and not from the recordings.
Sounds shorter than 400 ms, or too quiet to measure, keep their level, and Auralise warns about them.

### Auralising several sources

When you choose more than one source (Source on All in a scene with several sources, or several indices), Auralise adds
them at each receiver. A remark on the component says so.

* Each source plays the sound set on its [Source](CA_Source.md) component. A source without a sound is an error, and
  Auralise does not use its own sound.
* There is one signal per receiver, in branch `{receiver}`. With Level on Relative, the gain comes from the same mix
  at every connected receiver.
* **Save auralisation** writes one file per receiver (`<name>_mic_<receiver>.wav`). **Save RIR** still writes every
  source-receiver pair.

### Level

* **none** keeps the level of the responses, with every sound at the same loudness. The signals may clip.
* **relative** takes one gain from every connected pair, not only the chosen ones: the loudest connected pair would
  peak at -1 dBFS, and each chosen pair keeps its level difference to it. With added sources, it takes the gain from
  the same mix at every connected receiver.
* **individual** brings each signal to -1 dBFS.

### Saving

* **Save auralisation** writes the signals as WAV files. Choose a folder and a name: `take.wav` gives
  `take_mic_<r>_<s>.wav` per pair, with r and s the receiver and source indices, for example `take_mic_0_0.wav`,
  `take_mic_0_1.wav`. With added sources, it writes `take_mic_<r>.wav` per receiver.
* **Save RIR** writes the impulse responses of the chosen pairs the same way, at the chosen level (relative takes its
  gain from every connected response). Each file comes with a JSON file of its metadata, including the factor back to
  its raw level.

### Sounds and signals

* The Anechoic sound dropdown lists the bundled recordings and **Load...**, which opens a .wav, .flac, .aiff, .ogg or
  .mp3 file and then lists it by its name. The dropdown starts with nothing chosen and reads `...`.
* When a chosen pair's Source has no sound and Auralise has none either, Auralise warns and renders nothing.
* Each signal keeps the format of its impulse responses, shaped (samples, channels). Audio Player plays mono signals
  (on both channels) and binaural ones; ambisonic signals are for saving.

### Numbering of sources and receivers

The component numbers sources and receivers in the order the responses arrive: the n-th distinct source is source n,
and the same goes for receivers. Filtering or reordering the list of responses renumbers the pairs. The dropdowns list
them as `n: name`.
