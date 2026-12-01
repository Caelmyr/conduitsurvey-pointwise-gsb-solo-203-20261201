"""HTTP entry points for the local inspection desk."""

from io import BytesIO
import json
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from .imaging.values import InputError
from .operations import tools
from .packets import PACKET_INPUT_LIMIT
from .runreport import make_report
from .service import Desk
from .store import Library, Missing, RevisionConflict

ROOT = Path(__file__).resolve().parent.parent


def packet_form(file_key):
    upload = request.files.get(file_key)
    if not upload:
        raise InputError("Choose a file first.")
    metadata = request.form.get("metadata", "{}")
    if len(metadata) > 10000:
        raise InputError("The upload metadata is too long.")
    try:
        data = json.loads(metadata)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise InputError("The upload metadata is not readable JSON.") from exc
    return data, upload


def send_asset(asset, *, attachment=False):
    return send_file(
        BytesIO(asset.raw), mimetype=asset.mime, download_name=asset.name, as_attachment=attachment,
        etag=asset.key, max_age=0, conditional=True,
    )


def input_json():
    if not request.is_json:
        raise InputError("Use a JSON request for this operation.")
    return request.get_json()


def create_app(path=None):
    app = Flask(__name__, static_folder=str(ROOT / "static"), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = PACKET_INPUT_LIMIT + 750000
    app.config["MAX_FORM_MEMORY_SIZE"] = 600000
    app.config["MAX_FORM_PARTS"] = 10
    library = Library(path or os.environ.get("CONDUIT_DATA", str(ROOT / "runtime-data")))
    desk = Desk(library)

    @app.after_request
    def local_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(InputError)
    def wrong_input(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(BadRequest)
    def malformed(error):
        return jsonify(error="The request body could not be decoded."), 400

    @app.errorhandler(RequestEntityTooLarge)
    def exceeds_limit(error):
        return jsonify(error="The request exceeds the workstation upload limit."), 413

    @app.errorhandler(Missing)
    def lost(error):
        return jsonify(error=str(error)), 404

    @app.errorhandler(RevisionConflict)
    def changed(error):
        return jsonify(error=str(error), current_revision=error.current), 409

    @app.get("/")
    def home():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/health")
    def health():
        library.health()
        return jsonify(status="ready", application="ConduitSurvey", engine="1.0")

    @app.get("/api/tools")
    def list_tools():
        return jsonify(tools=tools())

    @app.get("/api/surveys")
    def available():
        return jsonify(surveys=desk.available())

    @app.post("/api/surveys")
    def new_survey():
        return jsonify(survey=desk.create(input_json())), 201

    @app.post("/api/demo")
    def demonstration():
        return jsonify(desk.demo())

    @app.post("/api/cell-demo")
    def cell_demonstration():
        return jsonify(desk.cell_demo())

    @app.post("/api/field-kits")
    def kit_import():
        _, upload = packet_form("archive")
        return jsonify(desk.import_kit(upload)), 201

    @app.post("/api/surveys/<pipe>/field-kit")
    def kit_export(pipe):
        return send_asset(desk.export_kit(pipe, input_json()), attachment=True)

    @app.get("/api/surveys/<pipe>")
    def one_survey(pipe):
        return jsonify(survey=desk.survey(pipe))

    @app.post("/api/surveys/<pipe>/note")
    def note(pipe):
        return jsonify(desk.note(pipe, input_json()))

    @app.post("/api/surveys/<pipe>/runs")
    def new_run(pipe):
        return jsonify(desk.new_run(pipe, input_json())), 201

    @app.get("/api/surveys/<pipe>/runs/<run>/dossier")
    def dossier(pipe, run):
        report = make_report(desk, pipe, run)
        mode = request.args.get("format", "json")
        if mode == "csv":
            return send_asset(report.csv(), attachment=True)
        if mode == "pdf":
            return send_asset(report.pdf(), attachment=True)
        if mode != "json":
            raise InputError("Choose JSON, CSV or PDF for the run dossier.")
        return jsonify(report.public())

    @app.post("/api/surveys/<pipe>/runs/<run>/captures")
    def import_capture(pipe, run):
        metadata, file = packet_form("photo")
        return jsonify(desk.add_capture(pipe, run, metadata, file, request.files.get("support"))), 201

    @app.get("/api/surveys/<pipe>/captures/<shot>/image")
    def capture_picture(pipe, shot):
        image = desk.capture_image(pipe, shot, request.args.get("layer", "original"))
        return send_asset(image)

    @app.get("/api/surveys/<pipe>/captures/<shot>/file/<kind>")
    def original_file(pipe, shot, kind):
        return send_asset(desk.capture_file(pipe, shot, kind), attachment=True)

    @app.post("/api/surveys/<pipe>/captures/<shot>/probe")
    def source_probe(pipe, shot):
        return jsonify(point=desk.native(pipe, shot, input_json()))

    @app.post("/api/surveys/<pipe>/captures/<shot>/markers")
    def source_marker(pipe, shot):
        return jsonify(desk.marker(pipe, shot, input_json())), 201

    @app.post("/api/surveys/<pipe>/preview")
    def preview(pipe):
        return jsonify(desk.preview(pipe, input_json()))

    @app.post("/api/surveys/<pipe>/preview-image")
    def preview_image(pipe):
        *_, result = desk.measure(pipe, input_json())
        return send_asset(desk.visual(result))

    @app.post("/api/surveys/<pipe>/readings")
    def save_reading(pipe):
        return jsonify(desk.save(pipe, input_json())), 201

    @app.get("/api/surveys/<pipe>/readings/<key>")
    def reading(pipe, key):
        return jsonify(reading=desk.reading(pipe, key))

    @app.get("/api/surveys/<pipe>/readings/<key>/file/<name>")
    def reading_file(pipe, key, name):
        inline = name == "observation.png" and request.args.get("inline") == "1"
        return send_asset(desk.reading_file(pipe, key, name), attachment=not inline)

    @app.get("/api/surveys/<pipe>/readings/<key>/check-attachments")
    def check_attachments(pipe, key):
        return jsonify(desk.attachment_check(pipe, key))

    @app.get("/api/surveys/<pipe>/readings/<key>/replay")
    def replay(pipe, key):
        return jsonify(desk.replay(pipe, key))

    @app.post("/api/surveys/<pipe>/readings/<key>/probe")
    def reading_probe(pipe, key):
        return jsonify(point=desk.reading_probe(pipe, key, input_json()))

    @app.post("/api/surveys/<pipe>/readings/<key>/decisions")
    def review(pipe, key):
        return jsonify(desk.decision(pipe, key, input_json())), 201

    @app.post("/api/surveys/<pipe>/readings/<key>/issue")
    def issue(pipe, key):
        return jsonify(desk.issue(pipe, key, input_json())), 201

    @app.post("/api/surveys/<pipe>/receive")
    def receive(pipe):
        data, file = packet_form("archive")
        return jsonify(desk.receive(pipe, data, file)), 201

    @app.get("/api/surveys/<pipe>/receipts/<key>")
    def receipt(pipe, key):
        return jsonify(receipt=desk.receipt(pipe, key))

    @app.get("/api/surveys/<pipe>/receipts/<key>/archive")
    def receipt_archive(pipe, key):
        return send_asset(desk.receipt_file(pipe, key), attachment=True)

    @app.post("/api/surveys/<pipe>/receipts/<key>/probe")
    def receipt_probe(pipe, key):
        return jsonify(point=desk.receipt_probe(pipe, key, input_json()))

    return app


def main():
    app = create_app()
    app.run(
        host=os.environ.get("CONDUIT_BIND", "127.0.0.1"),
        port=int(os.environ.get("CONDUIT_PORT", "8266")),
        debug=False, use_reloader=False, threaded=True,
    )


if __name__ == "__main__":
    main()
