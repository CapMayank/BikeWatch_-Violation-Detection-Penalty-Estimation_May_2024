import streamlit as st
import pandas as pd
import psycopg2
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from PIL import Image
import tempfile
import os
import boto3
import io
import cv2
import requests
from botocore.exceptions import NoCredentialsError
from ultralytics import YOLO
from env import load_dotenv
load_dotenv()

# Load the YOLO model
model = YOLO('C:/Users/StrawHat/BikeWatch_-Violation-Detection-Penalty-Estimation_May_2024/runs/detect/train/weights/best5.pt')
print(model.names)

# Label mappings
id2class_map = {
    '0': 'with helmet',
    '1': 'without helmet',
    '2': 'rider',
    '3': 'number_plate'
}

class2color_map = {
    'with helmet': (0, 255, 128),
    'without helmet': (255, 51, 51),
    'rider': (51, 255, 255),
    'number_plate': (224, 102, 255)
}

# Nanonets API details
NANONETS_API_KEY = os.getenv('NANONETS_API_KEY')
NANONETS_MODEL_ID = os.getenv('NANONETS_MODEL_ID')

def ocr_with_nanonets(image_path):
    url = f"https://app.nanonets.com/api/v2/OCR/Model/{NANONETS_MODEL_ID}/LabelFile/"
    data = {'file': open(image_path, 'rb')}
    response = requests.post(url, auth=(NANONETS_API_KEY, ''), files=data)
    result = response.json()
    if 'result' in result and len(result['result']) > 0 and 'prediction' in result['result'][0]:
        predictions = result['result'][0]['prediction']
        if len(predictions) > 0 and 'ocr_text' in predictions[0]:
            return predictions[0]['ocr_text']
    return None

def get_db_connection():
    return psycopg2.connect(
        dbname="bikewatch",
        user="bikeadmin",
        password="bikewatch",
        host="localhost",
        port="5432"
    )

def fetch_violations():
    conn = get_db_connection()
    try:
        # First query to fetch violations with related person details
        query = """
        SELECT v.id, v.date, v.veh_reg_id, v.rules_violated, v.total_penalty, v.image_url, p.name AS owner_name
        FROM "Violation" v
        JOIN "Vehicle" ve ON v.veh_reg_id = ve.registration_id
        JOIN "Person" p ON ve.person_id = p.id;
        """
        df = pd.read_sql(query, conn)

        # Second query to fetch all rules
        rule_query = 'SELECT * FROM "Rule"'
        rules_df = pd.read_sql(rule_query, conn)

        # Convert rules_violated from array of IDs to human-readable names
        rule_id_to_name = dict(zip(rules_df.id, rules_df.name))
        df['rules_violated'] = df['rules_violated'].apply(
            lambda rule_ids: [rule_id_to_name[rule_id] for rule_id in rule_ids]
        )

    except Exception as e:
        st.error(f"An error occurred while fetching violations: {e}")
        df = pd.DataFrame()

    finally:
        conn.close()

    return df



def fetch_rules():
    conn = get_db_connection()
    df = pd.read_sql('SELECT * FROM "Rule"', conn)
    conn.close()
    return df

def send_email(to_email, person_name, violations, total_penalty, veh_reg_id, date, image_path):
    from_email = os.getenv('EMAIL_USER')
    password = os.getenv('EMAIL_PASSWORD')

    violation_names = []
    for v in violations:
        if v == 1:
            violation_names.append("Helmet Violation")
        elif v == 2:
            violation_names.append("Multiple Rider Violation")

    subject = "Traffic Violation Notice"
    body = f"""
    <html>
    <body>
    <p>Dear {person_name},</p>

    <p>We have detected the following traffic violations associated with your vehicle:</p>

    <p><strong>Vehicle Registration Number:</strong> {veh_reg_id}</p>
    <p><strong>Date of Violation:</strong> {date}</p>
    <p><strong>Violations:</strong> {', '.join(violation_names)}</p>
    <p><strong>Total Penalty:</strong> {total_penalty} INR</p>

    <p>Please address these violations at your earliest convenience.</p>

    <p>Regards,<br>Traffic Enforcement Department</p>
    </body>
    </html>
    """

    server = smtplib.SMTP(host='smtp.office365.com', port=587)
    server.starttls()
    server.login(from_email, password)

    msg = MIMEMultipart()
    msg['From'] = from_email
    msg['To'] = to_email
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'html'))  # Changed 'plain' to 'html'

    # Attach the violation photo
    if image_path:
        with open(image_path, 'rb') as img_file:
            img_data = img_file.read()
            image_attachment = MIMEImage(img_data, name=os.path.basename(image_path))
            msg.attach(image_attachment)

    server.send_message(msg)
    server.quit()
    st.success(f"Email sent to {to_email}")


def handle_violations(predicted_number_plate, labels, image_path):
    conn = get_db_connection()
    cur = conn.cursor()

    try:
        cur.execute('SELECT person_id FROM "Vehicle" WHERE registration_id = %s', (predicted_number_plate,))
        person_id_result = cur.fetchone()
        if not person_id_result:
            st.error("Vehicle not found in the database")
            return
        person_id = person_id_result[0]

        cur.execute('SELECT "name", email, phone, address FROM "Person" WHERE id = %s', (person_id,))
        person_details = cur.fetchone()
        if not person_details:
            st.error("Person not found in the database")
            return
        person_name, person_email, person_phone, person_address = person_details

        violations = []
        num_without_helmets = labels.count('without helmet')
        num_with_helmets = labels.count('with helmet')
        total_riders = num_without_helmets + num_with_helmets

        st.text("Number of Riders: {}".format(total_riders))
        st.text("Number of Riders without Helmet: {}".format(num_without_helmets))
        
        if num_without_helmets > 0:
            violations.append(1)
            st.error("No Helmet found")
        if total_riders > 2:
            violations.append(2)
            st.error("More than two riders found")
        if not violations:
            st.info("No violations detected.")
            return

        total_penalty = 0
        for violation_id in violations:
            cur.execute('SELECT penalty_amount FROM "Rule" WHERE id = %s', (violation_id,))
            penalty_amount = cur.fetchone()
            if penalty_amount:
                total_penalty += penalty_amount[0]

        # Get the current date for the violation
        date = pd.Timestamp.now().strftime('%Y-%m-%d')

        cur.execute("""
            INSERT INTO "Violation" ("date", person_id, veh_reg_id, rules_violated, total_penalty, image_url)
            VALUES (CURRENT_DATE, %s, %s, %s, %s, %s)
        """, (person_id, predicted_number_plate, violations, total_penalty, image_path))
        conn.commit()
        

        st.success("Total penalty amount: {} INR".format(total_penalty))

        send_email(person_email, person_name, violations, total_penalty, predicted_number_plate, date, image_path)

    except Exception as e:
        st.error(f"An error occurred while handling violations: {e}")
    finally:
        cur.close()
        conn.close()



def process_image_from_local(uploaded_file):
    try:
        # Create a temporary file to save the uploaded image
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            temp_file.write(uploaded_file.getvalue())
            temp_image_path = temp_file.name

        # Log the temporary image path for debugging
        st.write(f"Temporary image path: {temp_image_path}")

        # Open the image using PIL
        image = Image.open(temp_image_path)
        orgImg = image.copy()

        # Convert RGBA to RGB if necessary
        if image.mode == 'RGBA':
            image = image.convert('RGB')

        # Save the image again to ensure it's in the correct format
        image.save(temp_image_path)
        
        # Log the temporary image path for debugging
        st.write(f"Temporary image path after saving: {temp_image_path}")

        # Perform prediction using the YOLO model
        results = model.predict(temp_image_path)
        r = results[0]
        img = r.orig_img
        bboxes = r.boxes.xyxy.tolist()
        labels = [id2class_map[str(int(c))] for c in r.boxes.cls.tolist()]

        number_plate_image_path = None
        for bbox, label in zip(bboxes, labels):
            color = class2color_map[label]
            x_min, y_min, x_max, y_max = [int(n) for n in bbox]

            if label == 'number_plate':
                number_plate_image = img[y_min:y_max, x_min:x_max]
                number_plate_image = cv2.cvtColor(number_plate_image, cv2.COLOR_BGR2RGB)
                number_plate_image_path = os.path.join(tempfile.gettempdir(), "number_plate.jpg")
                cv2.imwrite(number_plate_image_path, number_plate_image)

            img = cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)
            img = cv2.putText(
                img,
                label,
                (x_min, y_min + 10),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=color,
                thickness=2
            )
            # Display images side by side
        col1, col2 = st.columns(2)
        with col1:
            st.image(orgImg, caption='Original Image', width=500, output_format='PNG')

        with col2:
            st.image(img, caption='Processed Image', width=500, output_format='PNG')

        if number_plate_image_path:
            predicted_number_plate = ocr_with_nanonets(number_plate_image_path)
            if predicted_number_plate:
                st.text(f"Recognized Number Plate: {predicted_number_plate}")
                handle_violations(predicted_number_plate, labels, temp_image_path)
            else:
                st.error("Number plate not recognized")
                manual_number_plate = st.text_input("Enter the vehicle registration number:")
                if st.button("Submit"):
                    if manual_number_plate:
                        handle_violations(manual_number_plate, labels, temp_image_path)
                    else:
                        st.error("Please enter the vehicle registration number")

    except Exception as e:
        st.error(f"An error occurred: {e}")



def process_image_from_s3(bucket_name, folder_path, image_index):
    s3 = boto3.client('s3')
    try:
        response = s3.list_objects_v2(Bucket=bucket_name, Prefix=folder_path)

        if 'Contents' not in response:
            st.error(f"No objects found in folder: {folder_path}")
            return

        image_keys = [obj['Key'] for obj in response['Contents'] if not obj['Key'].endswith('/')]

        if image_index >= len(image_keys):
            st.error(f"Index {image_index} out of range. There are only {len(image_keys)} images.")
            return

        image_key = image_keys[image_index]
        st.info(f"Processing image: {image_key}")

        response = s3.get_object(Bucket=bucket_name, Key=image_key)
        image_data = response['Body'].read()
        image = Image.open(io.BytesIO(image_data))
        orgImg = image.copy()

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = os.path.join(temp_dir, os.path.basename(image_key))
            image.save(image_path)

            results = model.predict(image_path)
            r = results[0]
            img = r.orig_img
            bboxes = r.boxes.xyxy.tolist()
            labels = [id2class_map[str(int(c))] for c in r.boxes.cls.tolist()]

            number_plate_image_path = None
            for bbox, label in zip(bboxes, labels):
                color = class2color_map[label]
                x_min, y_min, x_max, y_max = [int(n) for n in bbox]

                if label == 'number_plate':
                    number_plate_image = img[y_min:y_max, x_min:x_max]
                    number_plate_image_path = os.path.join(temp_dir, "number_plate.jpg")
                    cv2.imwrite(number_plate_image_path, number_plate_image)

                img = cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)
                img = cv2.putText(
                    img,
                    label,
                    (x_min, y_min + 10),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=color,
                    thickness=2
                )

            st.image(orgImg, caption='Original Image', use_column_width=True)
            st.image(img, caption='Processed Image', use_column_width=True)

            if number_plate_image_path:
                predicted_number_plate = ocr_with_nanonets(number_plate_image_path)
                if predicted_number_plate:
                    st.info(f"Predicted Number Plate: {predicted_number_plate}")
                    handle_violations(predicted_number_plate, labels, image_path)
                else:
                    st.error("Number plate not recognized")
                    manual_number_plate = st.text_input("Enter the vehicle registration number:")
                    if st.button("Submit"):
                        if manual_number_plate:
                            handle_violations(manual_number_plate, labels, image_path)
                        else:
                            st.error("Please enter the vehicle registration number")

    except NoCredentialsError:
        st.error("Credentials not available")
    except Exception as e:
        st.error(f"An error occurred: {e}")



def main():
    st.set_page_config(page_title="Violation Detection Dashboard", layout="wide")

    st.sidebar.title("Navigation")
    choice = st.sidebar.selectbox("Choose a page:", ["Dashboard", "Upload & Process Image"])

    

    if choice == "Dashboard":
        st.title("Violation Dashboard")
        violations = fetch_violations()
        if not violations.empty:
            violations = violations.sort_values(by='date', ascending=False)  # Sort violations by date in descending order
            for index, row in violations.iterrows():
                with st.expander(f"**Date:** {row['date']} &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; **Vehicle Reg ID**: {row['veh_reg_id']} &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; **Owner**: {row['owner_name']}"):
                    st.subheader(f"**Vehicle Reg ID:** {row['veh_reg_id']}")
                    st.write(f"Violation ID: {row['id']}")
                    st.write(f"**Date:** {row['date']}")
                    st.write(f"**Owner Name:** {row['owner_name']}")
                    st.write(f"**Rules Violated:**")
                    for rule in row['rules_violated']:
                        st.markdown(f"- **{rule}**")
                    st.write(f"**Total Penalty:** {row['total_penalty']} INR")
                    st.image(row['image_url'], caption=f"Violation Image {row['id']}", width=300, output_format='PNG')
                
        else:
            st.write("No violations found.")

    elif choice == "Upload & Process Image":
        st.title("Upload & Process Image")

        upload_option = st.selectbox("Upload Image from:", ["Local", "AWS S3"])
        if upload_option == "Local":
            uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
            if uploaded_file is not None:
                with st.status("Processing...", expanded=True) as status:
                    process_image_from_local(uploaded_file)
                    status.update(label="Processed Successfully!", state="complete", expanded=True)
        elif upload_option == "AWS S3":
            bucket_name = st.text_input("Bucket Name")
            folder_path = st.text_input("Folder Path")
            image_index = st.number_input("Image Index", min_value=0, step=1, value=0)
            if st.button("Process"):
                process_image_from_s3(bucket_name, folder_path, image_index)

if __name__ == "__main__":
    main()