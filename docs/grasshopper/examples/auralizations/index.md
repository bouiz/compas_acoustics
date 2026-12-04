# Auralise a room in mono, binaural and ambisonics

The room of [A simple simulation in a shoebox room](../simple_simulation_shoebox/index.md), simulated three times,
once for each output format, and each result auralised: convolved with a recording of female speech so that you can
hear the room.

Download the definition: [auralizations.ghx](auralizations.ghx)

![The definition on the Grasshopper canvas](canvas.png)

## Walkthrough

1. **Room.** The definition builds the same room as [the shoebox example](../simple_simulation_shoebox/index.md):
   materials, [Acoustic Object](../../components/CA_Acoustic_Object.md) surfaces, a source, a receiver and an [Acoustic
   Scene](../../components/CA_Model.md).
2. **Mono.** [Simulate Mono](../../components/CA_Simulate_Mono.md) computes a one-channel impulse response.
   [Auralise](../../components/CA_Auralise.md) convolves it with a recording of speech, and the [Audio
   Player](../../components/CA_Audio_Player.md) plays the result.
3. **Binaural.** [Simulate Binaural](../../components/CA_Simulate_Binaural.md) computes a two-channel response for a
   listener's ears. Auralise and an Audio Player play it as for mono; listen with headphones.
4. **Ambisonics.** [Simulate Ambisonics](../../components/CA_Simulate_Ambisonics.md) computes a response that captures
   the sound from every direction, and Auralise convolves it with the same speech. You need a decoder to listen to an
   ambisonic signal, so this group has no player: *Save auralisation* writes the result to a WAV file instead.

Each simulation starts when you press its **Run** button. *Save RIR* on each Auralise writes the impulse responses to
WAV files.
