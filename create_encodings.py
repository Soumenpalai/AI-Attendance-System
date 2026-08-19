import os
import pickle
import face_recognition


# ==========================================
# FOLDER CONFIGURATION
# ==========================================

DATASET_FOLDER = "dataset"
ENCODING_FOLDER = "encodings"

ENCODING_FILE = os.path.join(
    ENCODING_FOLDER,
    "encodings.pkl"
)


# ==========================================
# CREATE ENCODING FOLDER
# ==========================================

os.makedirs(ENCODING_FOLDER, exist_ok=True)


# ==========================================
# STORAGE
# ==========================================

known_encodings = []
known_names = []
known_ids = []


# ==========================================
# READ STUDENT FOLDERS
# ==========================================

print()
print("=" * 50)
print("CREATING FACE ENCODINGS")
print("=" * 50)


if not os.path.exists(DATASET_FOLDER):

    print("Dataset folder not found.")

    exit()


student_folders = os.listdir(DATASET_FOLDER)


for student_folder in student_folders:

    folder_path = os.path.join(
        DATASET_FOLDER,
        student_folder
    )


    # শুধু folder process করবে

    if not os.path.isdir(folder_path):
        continue


    # Example:
    # student_001

    student_id = student_folder.replace(
        "student_",
        ""
    )


    print()
    print("Processing Student:", student_id)


    # ======================================
    # READ IMAGES
    # ======================================

    image_files = os.listdir(folder_path)


    for image_file in image_files:

        image_path = os.path.join(
            folder_path,
            image_file
        )


        # শুধু image file

        if not image_file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue


        print("Processing:", image_file)


        try:

            # Load image

            image = face_recognition.load_image_file(
                image_path
            )


            # Find faces

            face_locations = face_recognition.face_locations(
                image
            )


            if len(face_locations) == 0:

                print(
                    "  No face found - skipped"
                )

                continue


            if len(face_locations) > 1:

                print(
                    "  Multiple faces found - skipped"
                )

                continue


            # ==================================
            # CREATE FACE ENCODING
            # ==================================

            encodings = face_recognition.face_encodings(
                image,
                face_locations
            )


            if len(encodings) == 0:

                print(
                    "  Encoding failed"
                )

                continue


            encoding = encodings[0]


            # Save encoding

            known_encodings.append(
                encoding
            )

            known_names.append(
                student_id
            )

            known_ids.append(
                student_id
            )


            print(
                "  Encoding created successfully ✓"
            )


        except Exception as error:

            print(
                "  Error:",
                error
            )


# ==========================================
# SAVE ENCODINGS
# ==========================================

data = {

    "encodings": known_encodings,

    "names": known_names,

    "ids": known_ids

}


with open(
    ENCODING_FILE,
    "wb"
) as file:

    pickle.dump(
        data,
        file
    )


# ==========================================
# RESULT
# ==========================================

print()
print("=" * 50)

print(
    "Total face encodings:",
    len(known_encodings)
)

print(
    "Saved to:",
    ENCODING_FILE
)

print("=" * 50)

print()
print("Face encoding completed successfully! ✓")