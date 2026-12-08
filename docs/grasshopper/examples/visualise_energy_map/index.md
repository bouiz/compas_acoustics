# Map the sound level in a room

The sound pressure level of a source over a plane above the floor: blue where it is lowest, red where it is
highest.

Download the definition: [visualise_energy_map.ghx](visualise_energy_map.ghx)

![The definition on the Grasshopper canvas](canvas.png)

![The energy map in the Rhino viewport](viewport.png)

## Walkthrough

1. **Materials and objects.** [Material Library](../../components/CA_Material_Library.md) picks a material, and
   [Acoustic Object](../../components/CA_Acoustic_Object.md) gives it to the room's surfaces. Together, the surfaces
   enclose the room.
2. **Source and receiver.** [Source](../../components/CA_Source.md) emits the sound and
   [Receiver](../../components/CA_Receiver.md) listens to it. A curve sets each one's position and the direction it
   faces. Here the source is directional and aims along its curve.
3. **Scene.** [Acoustic Scene](../../components/CA_Model.md) collects the object, the source and the receiver into one
   model.
4. **Analysis plane.** List Item takes the floor from the room's surfaces, and Move lifts it to about ear height.
5. **Energy map.** [Visualise Energy Map](../../components/CA_Visualise_Energy_Map.md) divides the plane into small
   faces and colours each by the sound level there. It runs when you press **Run** and reports the lowest and highest
   level.
