from flask import Flask, render_template, request, jsonify
import os
import base64
import sqlite3
from datetime import datetime
import pickle

import cv2
import numpy as np
import face_recognition


# =========================================================
# APP
# =========================================================

app = Flask(__name__)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FOLDER = os.path.join(BASE_DIR, "dataset")
ENCODING_FOLDER = os.path.join(BASE_DIR, "encodings")

DATABASE_FILE = os.path.join(BASE_DIR, "database.db")
ENCODING_FILE = os.path.join(
    ENCODING_FOLDER,
    "encodings.pkl"
)

os.makedirs(DATASET_FOLDER, exist_ok=True)
os.makedirs(ENCODING_FOLDER, exist_ok=True)


# =========================================================
# DATABASE
# =========================================================

def get_db():
    connection = sqlite3.connect(DATABASE_FILE)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():

    connection = get_db()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            roll TEXT NOT NULL,
            class_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT NOT NULL,
            UNIQUE(student_id, date)
        )
    """)

    connection.commit()
    connection.close()


# =========================================================
# ENCODING FUNCTIONS
# =========================================================

def load_encodings():

    if not os.path.exists(ENCODING_FILE):
        return {
            "encodings": [],
            "names": [],
            "ids": []
        }

    try:

        with open(ENCODING_FILE, "rb") as file:
            data = pickle.load(file)

        return data

    except Exception as error:

        print("Encoding load error:", error)

        return {
            "encodings": [],
            "names": [],
            "ids": []
        }


def save_encodings(data):

    with open(ENCODING_FILE, "wb") as file:
        pickle.dump(data, file)


def create_student_encoding(student_id):

    student_folder = os.path.join(
        DATASET_FOLDER,
        f"student_{student_id}"
    )

    if not os.path.exists(student_folder):
        return {
            "success": False,
            "message": "Student dataset folder not found."
        }

    data = load_encodings()

    # Remove old encoding for this student
    new_encodings = []
    new_names = []
    new_ids = []

    for encoding, name, sid in zip(
        data.get("encodings", []),
        data.get("names", []),
        data.get("ids", [])
    ):

        if str(sid) != str(student_id):

            new_encodings.append(encoding)
            new_names.append(name)
            new_ids.append(sid)

    valid_count = 0

    image_files = os.listdir(student_folder)

    for image_file in image_files:

        if not image_file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        image_path = os.path.join(
            student_folder,
            image_file
        )

        try:

            image = face_recognition.load_image_file(
                image_path
            )

            locations = face_recognition.face_locations(
                image
            )

            if len(locations) == 0:
                print(
                    "No face:",
                    image_file
                )
                continue

            if len(locations) > 1:
                print(
                    "Multiple faces:",
                    image_file
                )
                continue

            encodings = face_recognition.face_encodings(
                image,
                locations
            )

            if not encodings:
                continue

            new_encodings.append(encodings[0])
            new_names.append(str(student_id))
            new_ids.append(str(student_id))

            valid_count += 1

        except Exception as error:

            print(
                "Encoding error:",
                image_file,
                error
            )

    data = {
        "encodings": new_encodings,
        "names": new_names,
        "ids": new_ids
    }

    save_encodings(data)

    return {
        "success": valid_count > 0,
        "count": valid_count,
        "message": (
            f"{valid_count} face encoding(s) created."
            if valid_count > 0
            else "No valid face found in the photos."
        )
    }


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return render_template("index.html")


# =========================================================
# REGISTER
# =========================================================

@app.route("/register")
def register():

    return render_template("register.html")


# =========================================================
# ATTENDANCE
# =========================================================

@app.route("/attendance")
def attendance():

    return render_template("attendance.html")


# =========================================================
# REPORT
# =========================================================

@app.route("/report")
def report():

    return render_template("report.html")


# =========================================================
# SAVE STUDENT
# =========================================================

@app.route("/save_student", methods=["POST"])
def save_student():

    try:

        data = request.get_json()

        if not data:

            return jsonify({
                "success": False,
                "message": "No data received."
            })

        student_id = data.get(
            "student_id",
            ""
        ).strip()

        name = data.get(
            "name",
            ""
        ).strip()

        roll = data.get(
            "roll",
            ""
        ).strip()

        class_name = data.get(
            "class_name",
            ""
        ).strip()

        images = data.get(
            "images",
            []
        )


        # -------------------------------------------------
        # VALIDATION
        # -------------------------------------------------

        if not student_id:

            return jsonify({
                "success": False,
                "message": "Student ID is required."
            })

        if not name:

            return jsonify({
                "success": False,
                "message": "Student name is required."
            })

        if not roll:

            return jsonify({
                "success": False,
                "message": "Roll number is required."
            })

        if not class_name:

            return jsonify({
                "success": False,
                "message": "Class is required."
            })

        if len(images) < 5:

            return jsonify({
                "success": False,
                "message": "Please capture 5 photos."
            })


        # -------------------------------------------------
        # CHECK DUPLICATE STUDENT
        # -------------------------------------------------

        connection = get_db()

        existing = connection.execute(
            """
            SELECT student_id
            FROM students
            WHERE student_id = ?
            """,
            (student_id,)
        ).fetchone()

        if existing:

            connection.close()

            return jsonify({
                "success": False,
                "message": "Student ID already exists."
            })


        # -------------------------------------------------
        # SAVE STUDENT
        # -------------------------------------------------

        now = datetime.now()

        connection.execute(
            """
            INSERT INTO students
            (
                student_id,
                name,
                roll,
                class_name,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                student_id,
                name,
                roll,
                class_name,
                now.strftime("%Y-%m-%d %H:%M:%S")
            )
        )

        connection.commit()
        connection.close()


        # -------------------------------------------------
        # CREATE STUDENT FOLDER
        # -------------------------------------------------

        student_folder = os.path.join(
            DATASET_FOLDER,
            f"student_{student_id}"
        )

        os.makedirs(
            student_folder,
            exist_ok=True
        )


        # -------------------------------------------------
        # SAVE PHOTOS
        # -------------------------------------------------

        saved_images = 0

        for index, image_data in enumerate(images):

            try:

                if "," in image_data:

                    image_data = image_data.split(
                        ",",
                        1
                    )[1]

                image_bytes = base64.b64decode(
                    image_data
                )

                image_path = os.path.join(
                    student_folder,
                    f"{student_id}_{index + 1}.jpg"
                )

                with open(
                    image_path,
                    "wb"
                ) as file:

                    file.write(image_bytes)

                saved_images += 1

            except Exception as error:

                print(
                    "Image save error:",
                    error
                )


        if saved_images == 0:

            return jsonify({
                "success": False,
                "message": "Could not save photos."
            })


        # -------------------------------------------------
        # CREATE FACE ENCODINGS
        # -------------------------------------------------

        encoding_result = create_student_encoding(
            student_id
        )


        if not encoding_result["success"]:

            return jsonify({

                "success": False,

                "message":
                    "Student saved, but no valid face "
                    "was detected. Please register again "
                    "with clear face photos."

            })


        # -------------------------------------------------
        # SUCCESS
        # -------------------------------------------------

        return jsonify({

            "success": True,

            "message":
                f"Student registered successfully! "
                f"{saved_images} photos saved and "
                f"{encoding_result['count']} face encodings created.",

            "student_id": student_id,

            "name": name,

            "photos": saved_images,

            "encodings": encoding_result["count"]

        })


    except Exception as error:

        print(
            "SAVE STUDENT ERROR:",
            error
        )

        return jsonify({

            "success": False,

            "message":
                f"Server error: {str(error)}"

        })


# =========================================================
# FACE RECOGNITION
# =========================================================

@app.route(
    "/recognize",
    methods=["POST"]
)
def recognize():

    try:

        data = request.get_json()

        if not data or not data.get("image"):

            return jsonify({
                "success": False,
                "message": "No image received."
            })


        image_data = data["image"]

        if "," in image_data:

            image_data = image_data.split(
                ",",
                1
            )[1]


        image_bytes = base64.b64decode(
            image_data
        )


        # -------------------------------------------------
        # DECODE IMAGE
        # -------------------------------------------------

        np_array = np.frombuffer(
            image_bytes,
            np.uint8
        )

        frame = cv2.imdecode(
            np_array,
            cv2.IMREAD_COLOR
        )


        if frame is None:

            return jsonify({
                "success": False,
                "message": "Invalid image."
            })


        # OpenCV BGR -> RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        # -------------------------------------------------
        # FIND FACES
        # -------------------------------------------------

        locations = face_recognition.face_locations(
            rgb_frame
        )

        if not locations:

            return jsonify({

                "success": True,

                "recognized": False,

                "message": "No face detected."

            })


        face_encodings = face_recognition.face_encodings(
            rgb_frame,
            locations
        )


        data = load_encodings()

        known_encodings = data.get(
            "encodings",
            []
        )

        known_ids = data.get(
            "ids",
            []
        )


        if not known_encodings:

            return jsonify({

                "success": False,

                "message":
                    "No registered face encodings found."

            })


        results = []


        # -------------------------------------------------
        # RECOGNIZE EACH FACE
        # -------------------------------------------------

        for face_encoding in face_encodings:

            distances = face_recognition.face_distance(
                known_encodings,
                face_encoding
            )

            if len(distances) == 0:
                continue

            best_index = int(
                np.argmin(distances)
            )

            best_distance = float(
                distances[best_index]
            )

            # Lower = better.
            # 0.48 is a reasonably strict threshold.
            if best_distance <= 0.48:

                student_id = str(
                    known_ids[best_index]
                )

                connection = get_db()

                student = connection.execute(
                    """
                    SELECT
                        student_id,
                        name,
                        roll,
                        class_name
                    FROM students
                    WHERE student_id = ?
                    """,
                    (student_id,)
                ).fetchone()

                connection.close()


                if student:

                    today = datetime.now().strftime(
                        "%Y-%m-%d"
                    )

                    now_time = datetime.now().strftime(
                        "%H:%M:%S"
                    )


                    # -----------------------------------------
                    # CHECK TODAY'S ATTENDANCE
                    # -----------------------------------------

                    connection = get_db()

                    existing = connection.execute(
                        """
                        SELECT *
                        FROM attendance
                        WHERE student_id = ?
                        AND date = ?
                        """,
                        (
                            student_id,
                            today
                        )
                    ).fetchone()


                    if existing:

                        status = "Already Present"
                        attendance_saved = False

                    else:

                        connection.execute(
                            """
                            INSERT INTO attendance
                            (
                                student_id,
                                name,
                                date,
                                time,
                                status
                            )
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                student["student_id"],
                                student["name"],
                                today,
                                now_time,
                                "Present"
                            )
                        )

                        connection.commit()

                        status = "Present"
                        attendance_saved = True


                    connection.close()


                    results.append({

                        "student_id":
                            student["student_id"],

                        "name":
                            student["name"],

                        "roll":
                            student["roll"],

                        "class_name":
                            student["class_name"],

                        "distance":
                            round(
                                best_distance,
                                4
                            ),

                        "status":
                            status,

                        "attendance_saved":
                            attendance_saved

                    })


        if not results:

            return jsonify({

                "success": True,

                "recognized": False,

                "message":
                    "Face not recognized."

            })


        return jsonify({

            "success": True,

            "recognized": True,

            "results": results

        })


    except Exception as error:

        print(
            "RECOGNITION ERROR:",
            error
        )

        return jsonify({

            "success": False,

            "message":
                f"Recognition error: {str(error)}"

        })


# =========================================================
# REPORT API
# =========================================================

@app.route(
    "/api/report",
    methods=["GET"]
)
def api_report():

    try:

        selected_date = request.args.get(
            "date",
            ""
        ).strip()


        connection = get_db()


        if selected_date:

            rows = connection.execute(
                """
                SELECT
                    student_id,
                    name,
                    date,
                    time,
                    status
                FROM attendance
                WHERE date = ?
                ORDER BY time DESC
                """,
                (selected_date,)
            ).fetchall()

        else:

            rows = connection.execute(
                """
                SELECT
                    student_id,
                    name,
                    date,
                    time,
                    status
                FROM attendance
                ORDER BY date DESC, time DESC
                """
            ).fetchall()


        connection.close()


        return jsonify({

            "success": True,

            "records": [
                dict(row)
                for row in rows
            ]

        })


    except Exception as error:

        return jsonify({

            "success": False,

            "message":
                str(error)

        })


# =========================================================
# STUDENT LIST API
# =========================================================

@app.route(
    "/api/students",
    methods=["GET"]
)
def api_students():

    connection = get_db()

    rows = connection.execute(
        """
        SELECT
            student_id,
            name,
            roll,
            class_name,
            created_at
        FROM students
        ORDER BY student_id
        """
    ).fetchall()

    connection.close()


    return jsonify({

        "success": True,

        "students": [
            dict(row)
            for row in rows
        ]

    })


# =========================================================
# OPENCV TEST
# =========================================================

@app.route("/test_opencv")
def test_opencv():

    try:

        return jsonify({

            "success": True,

            "opencv_version":
                cv2.__version__,

            "message":
                "OpenCV is working correctly."

        })

    except Exception as error:

        return jsonify({

            "success": False,

            "message":
                str(error)

        })


# =========================================================
# START
# =========================================================

if __name__ == "__main__":

    init_database()

    print()
    print("=" * 60)
    print("AI ATTENDANCE SYSTEM")
    print("=" * 60)
    print("Database:", DATABASE_FILE)
    print("Dataset :", DATASET_FOLDER)
    print("Encoding:", ENCODING_FILE)
    print()
    print("Open:")
    print("http://127.0.0.1:5000")
    print("=" * 60)
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )