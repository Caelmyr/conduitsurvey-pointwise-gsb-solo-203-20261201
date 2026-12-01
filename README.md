# ConduitSurvey

ConduitSurvey is a local workbench for comparing calibrated images of the inside of a pipe. It keeps the uploaded photographs and independent support masks alongside derived measurements. The included Cedar 12 survey is synthetic training material.

## Start the workbench

Run `./start.sh` with Docker and Docker Compose, then open `http://127.0.0.1:8266/`. The service listens on the host loopback interface. Set `CONDUIT_PORT` to use another local port. `docker compose stop` stops the service. The Compose volume `inspection-data` holds the survey database, original files and saved evidence across container recreation.

## Inspect a survey

1. Open **Training survey** to see the samples, or create a survey with a pipe diameter and station datum. Add an inspection run and import a photograph. PNG, JPEG, WebP and TIFF images are supported. An optional grayscale PNG or TIFF support mask must use the same detector dimensions. Each file is limited to 14 MiB, each edge to 1,600 pixels, and the image to 1.1 megapixels.
2. Enter each capture’s centre station and measured axial span in millimetres, centre clock and measured arc in degrees, and detector direction. Station increases away from the datum and clock increases clockwise from the crown. The workbench converts detector pixels into station and angle under that supplied calibration. Its geometric comparisons are limited to the visible surface covered by the captures.
3. Select **Original**, **Support**, or **Luminance** to inspect the source. Click an original position to read its detector coordinate, physical location and original RGB, or store a named marker. Alpha, independent support and camera frame boundaries can each leave a point unmeasured.
4. Use a region, transect, joint cross-section, surface component, optical reference or coverage tool to prepare a reading. Select a second photo for repeat coverage, wall maps, colour, brightness, registration landmarks, or side-by-side transects. Runs also have a dossier of captures, coverage and saved findings.
5. Save the measurement once it has been reviewed. The saved reading can be replayed from its original sources and downloaded as an image, CSV, numeric planes where applicable, or PDF. A decision records the reviewer and their note.
6. Issue an inspection ZIP to transfer a reading. The receiver can verify the files and read a point from any original included in the ZIP. When transferring an entire run’s original materials, export a field kit and import it as a new survey.

## Equal-size wall cell registry and repeat darkening

**Cell darkening trainer** builds a deterministic synthetic segment: two calibrated 64×32 historical photographs that split the band at a detector-column seam (with a one-column overlap carrying a bright/dark disagreement) and one calibrated new original with controlled newly dark, already-dark, brightened and independently masked positions.

- **Adopted wall cell grid** lays one equal-size grid over the station/clock band you give. Every original pixel counts as the physical rectangle from its half-pixel edge to the opposite half-pixel edge, projected with that capture’s separate axial and clock scales. Independent support masks and this-photo gaps are excluded; overlapping real images are unioned on an elementary plane so the same measured wall area is counted once, never treated as a full cell from a cell-centre sample. A cell is usable only when the historical real images fill the whole cell. Bands crossing 12 o’clock stay connected on an unwrapped clock axis.
- Give the cell width, clock cell width, the allowed axial start offsets and any legacy frames. The workbench ranks the offsets first by complete usable area and then by how many legacy frames sit wholly inside one complete cell, reports every candidate and the lead/tail edge margins separately, and writes an explicit trade-off note when an area-first choice crosses a legacy frame. A forced offset adopts a different non-dominated choice. Each saved cell keeps the real original capture and native pixel coordinates that witness it; click a cell to open them.
- **Repeat cell darkening** reopens a saved adopted grid (the picker is also available inside **Repeat change footprints**) and compares the new calibrated original against the historical union. Linear luminance at or below 0.30 is dark. Only positions bright in every old witness and dark in the new photograph enter the confirmed lower bound; already-dark and now-bright positions are excluded; missing new pixels and overlapping old photos that disagree bright versus dark can only raise the possible upper bound and are held for judgement. A complete cell is *qualified* at one eighth confirmed area, *not qualified* below one eighth possible area, or an *evidence gap* awaiting an in-position source. Lower and upper new-darkening areas are reported per cell with the original photographs and masks reachable from each cell.

The sample observations describe wall imagery and visibility. The operational tools report only what their input sources and calibration support.
