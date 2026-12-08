* The polar response follows ISO 17497-2, 3.8.
* 0 dB is the level of the specular reflection of the flat reference. A direction at 0 dB sits at `radius` from the
  centre, and a direction at `floor_db` or below at 3 % of the radius, near the centre.
* Blue shows the lowest level and red the highest. Each face takes the mean level of its vertices; `levels` gives one
  value per vertex, before the component splits the mesh into faces.
* The `preview` dropdown labels each incidence direction with its colatitude (theta) and azimuth (phi) in degrees.
* With `centre` empty, the balloon sits at the centre of the sample as Scattering Sample draws it: the centroid of its
  footprint in x and y, its top in z. A result made before the lab recorded the sample sits at the origin.
* The Preview button shows or hides the drawing.
