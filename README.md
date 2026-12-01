# ConduitSurvey

ConduitSurvey is a local workbench for comparing calibrated images of the inside of a pipe. It keeps the uploaded photographs and independent support masks alongside derived measurements. The included Cedar 12 survey is synthetic training material.

## Start the workbench

Run `./start.sh` with Docker and Docker Compose, then open `http://127.0.0.1:8266/`. The service listens on the host loopback interface. Set `CONDUIT_PORT` to use another local port. `docker compose stop` stops the service. The Compose volume `inspection-data` holds the survey database, original files and saved evidence across container recreation.

## Inspect a survey

1. Open **Training survey** to see the samples, or create a survey with a pipe diameter and station datum. Add an inspection run and import a photograph. PNG, JPEG, WebP and TIFF images are supported. An optional grayscale PNG or TIFF support mask must use the same detector dimensions. Each file is limited to 14 MiB, each edge to 1,600 pixels, and the image to 1.1 megapixels.
2. Enter each capture’s centre station and measured axial span in millimetres, centre clock and measured arc in degrees, and detector direction. Station increases away from the datum and clock increases clockwise from the crown. The workbench converts detector pixels into station and angle under that supplied calibration. Its geometric comparisons are limited to the visible surface covered by the captures.
3. Select **Original**, **Support**, or **Luminance** to inspect the source. Click an original position to read its detector coordinate, physical location and original RGB, or store a named marker. Alpha, independent support and camera frame boundaries can each leave a point unmeasured.
4. Use a region, transect, joint cross-section, joint review, surface component, optical reference or coverage tool to prepare a reading. Select a second photo for repeat coverage, wall maps, colour, brightness, registration landmarks, side-by-side transects, or a repeat joint displacement check. Runs also have a dossier of captures, coverage and saved findings.
5. Save the measurement once it has been reviewed. The saved reading can be replayed from its original sources and downloaded as an image, CSV, numeric planes where applicable, or PDF. A decision records the reviewer and their note.
6. Issue an inspection ZIP to transfer a reading. The receiver can verify the files and read a point from any original included in the ZIP. When transferring an entire run’s original materials, export a field kit and import it as a new survey.

## Joint and sleeve-shoulder review

The **Joint cross-section review** separates a moving joint from a fixed sleeve shoulder on one original. Click one point on each line at the same clock; the sheet then takes the nearest native row at every clock step in the requested range and only keeps notches that meet the linear light-drop and two-sided shoulder rules. A missing image breaks a line and is never bridged to the neighbouring notch. The adopted arc is the longest continuous run where both native lines are observed at every station and which contains the clicked clock, and the sheet records which other calibrated captures could independently photograph the whole arc (joint and a usable shoulder zero) or only part of it.

A saved review feeds **Repeat joint displacement**. Pick the sheet and any repeat photograph — including newly imported photos — and the tool searches the same physical stations. One station zero offset is fitted globally from the fixed sleeve-shoulder pairs (within ±4 mm and a 1 mm per-pair tolerance), then one directed joint displacement is fitted globally over the whole arc (at most 6 mm). Rows are never zeroed individually and a shoulder is never treated as a joint. When every corrected pair lands within ±1.25 mm the check passes; when they all exceed the band on one side it reports that directional exceedance; evidence that rejects a single common offset or displacement, or missing images that could change the conclusion, leaves the reading awaiting a re-shoot with the original positions listed.

The sample observations describe wall imagery and visibility. The operational tools report only what their input sources and calibration support.
