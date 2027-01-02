# A tube that changes shape: listening example

A synthesized pad, first as it comes out of the oscillator and then through a simulated tube, like the body of a wind instrument. In the second part the tube goes slowly from a cylinder to a flaring horn and back.

<audio controls preload="none" src="../assets/duct_audio/lerch_dry_then_duct.wav">
  <a href="../assets/duct_audio/lerch_dry_then_duct.wav">Download the audio file</a>
</audio>

| time | what is heard |
|---|---|
| 0 to 8 s | the oscillator alone, a held chord at 110, 165, 220 and 275 Hz |
| 8.5 to 24.5 s | the same chord through the tube: cylinder, horn, cylinder |

The oscillator is the one built on the [Lerch transcendent](papers/lerch_sound.md); each note of the chord is played by two copies of it, slightly out of tune with each other. The source code of the tube filter is not published.
