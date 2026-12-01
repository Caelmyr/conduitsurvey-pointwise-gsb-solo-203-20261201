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

The sample observations describe wall imagery and visibility. The operational tools report only what their input sources and calibration support.
