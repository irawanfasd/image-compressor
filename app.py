from flask import (
    Flask,
    render_template,
    request,
    jsonify
)

from werkzeug.utils import secure_filename

from sklearn.decomposition import PCA

from PIL import Image

import numpy as np
import zipfile
import uuid
import gc
import os
import time


app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(
    RESULT_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

MAX_SIZE = 400


@app.route("/")
def index():
    return render_template(
        "index.html"
    )


@app.route(
    "/compress",
    methods=["POST"]
)
def compress():

    start_time = time.time()

    try:

        files = request.files.getlist(
            "images"
        )

        if (
            not files or
            files[0].filename == ""
        ):
            return jsonify({
                "error":
                "No file selected"
            }), 400

        auto_pca = (
            request.form.get(
                "auto_pca"
            ) == "true"
        )

        n_components = int(
            request.form.get(
                "n_components",
                5
            )
        )

        results = []

        generated_files = []

        total_original = 0
        total_compressed = 0

        variance_data = []

        total_files = 0


        for file in files:

            filename = secure_filename(
                file.filename
            )

            filepath = os.path.join(
                app.config[
                    "UPLOAD_FOLDER"
                ],
                filename
            )

            file.save(filepath)

            original_size = (
                os.path.getsize(
                    filepath
                ) / 1024
            )

            img = Image.open(
                filepath
            ).convert(
                "RGB"
            )

            img.thumbnail(
                (
                    MAX_SIZE,
                    MAX_SIZE
                ),
                Image.LANCZOS
            )

            img_np = np.array(
                img
            )

            h, w, c = (
                img_np.shape
            )

            reconstructed_channels = []

            file_variance = []

            for channel in range(c):

                data = img_np[
                    :,
                    :,
                    channel
                ]

                if auto_pca:

                    pca = PCA(
                        0.95
                    )

                else:

                    max_comp = min(
                        n_components,
                        data.shape[0],
                        data.shape[1]
                    )

                    pca = PCA(
                        n_components=max_comp
                    )

                transformed = (
                    pca.fit_transform(
                        data
                    )
                )

                reconstructed = (
                    pca.inverse_transform(
                        transformed
                    )
                )

                reconstructed_channels.append(
                    reconstructed
                )

                file_variance.extend(
                    pca.explained_variance_ratio_.tolist()
            	)

            img_result = np.stack(
                reconstructed_channels,
                axis=2
            )

            img_result = np.clip(
                img_result,
                0,
                255
            ).astype(
                np.uint8
            )

            result_filename = (
                f"compressed_{filename}"
            )

            result_path = os.path.join(
                app.config[
                    "RESULT_FOLDER"
                ],
                result_filename
            )

            Image.fromarray(
                img_result
            ).save(
                result_path,
                optimize=True,
                quality=85
            )

            compressed_size = (
                os.path.getsize(
                    result_path
                ) / 1024
            )

            ratio = max(
                0,
                round(
                    (
                        1 -
                        compressed_size /
                        original_size
                    ) * 100,
                    2
                )
            )

            total_original += (
                original_size
            )

            total_compressed += (
                compressed_size
            )

            total_files += 1

            variance_data.extend(
                file_variance
            )

            generated_files.append(
                result_path
            )

            results.append({

                "name":
                    filename,

                "original":
                    f"/pca/static/uploads/{filename}",

                "result":
                    f"/pca/static/results/{result_filename}",

                "download_url":
                    f"/pca/static/results/{result_filename}",

                "original_size":
                    round(
                        original_size,
                        2
                    ),

                "compressed_size":
                    round(
                        compressed_size,
                        2
                    ),

                "ratio":
                    ratio

            })

        zip_name = (
            f"{uuid.uuid4()}.zip"
        )

        zip_path = os.path.join(
            app.config[
                "RESULT_FOLDER"
            ],
            zip_name
        )

        with zipfile.ZipFile(
            zip_path,
            "w",
            zipfile.ZIP_DEFLATED
        ) as zipf:

            for item in generated_files:

                zipf.write(
                    item,
                    arcname=os.path.basename(
                        item
                    )
                )

        runtime = round(
            time.time() -
            start_time,
            3
        )

        total_saved = round(
            total_original -
            total_compressed,
            2
        )

        avg_ratio = max(
            0,
            round(
                (
                    1 -
                    total_compressed /
                    total_original
                ) * 100,
                2
            )
        ) if total_original > 0 else 0

        variance_preserved = 0

        if variance_data:

            variance_preserved = round(
                (
                    sum(
                        variance_data
                    ) /
                    len(
                        variance_data
                    )
                ) * 100,
                2
            )

        gc.collect()

        return jsonify({

            "success": True,

            "files":
                results,

            "zip":
                f"/pca/static/results/{zip_name}",

            "stats": {

                "total_files":
                    total_files,

                "total_original":
                    round(
                        total_original,
                        2
                    ),

                "total_compressed":
                    round(
                        total_compressed,
                        2
                    ),

                "total_saved":
                    total_saved,

                "avg_ratio":
                    avg_ratio,

                "runtime":
                    runtime,

                "variance_preserved":
                    variance_preserved

            },

            "variance":
                variance_data[:50]

        })

    except Exception as e:

        return jsonify({
            "error":
            str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5002,
        debug=False
    )
