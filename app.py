import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sqlite3
import os
from flask import send_file
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "..", "static", "uploads")

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app = Flask(__name__, template_folder="../templates", static_folder="../static")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- DATABASE ----------------

def get_db():
    return sqlite3.connect("users.db")


# Farmers table
with get_db() as con:
    con.execute("""
    CREATE TABLE IF NOT EXISTS farmers(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        father_name TEXT,
        mobile TEXT,
        aadhaar TEXT,
        village TEXT,
        taluk TEXT,
        district TEXT,
        state TEXT,
        patta_no TEXT,
        survey_no TEXT,
        land_area TEXT,
        crop_name TEXT,
        sowing_date TEXT,
        season TEXT,
        bank_name TEXT,
        account_no TEXT,
        ifsc TEXT,
        password TEXT
    )
    """)

# Crop report table
with get_db() as con:
    con.execute("""
    CREATE TABLE IF NOT EXISTS crop_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        farmer_name TEXT,
        crop_type TEXT,
        damage_type TEXT,
        image_path TEXT,
        description TEXT
    )
    """)


# ---------------- AI MODEL ----------------

# ---------------- AI MODEL ----------------

classes = ["drought", "flood", "healthy", "pest"]

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])
damage_info = {

"drought":{
"reason":"Low rainfall or lack of irrigation",
"life":"Crop may survive 10-20 days with limited water",
"insurance":"Medium chance"
},

"flood":{
"reason":"Heavy rainfall or water logging",
"life":"Roots may rot within 3-5 days",
"insurance":"High chance"
},

"pest":{
"reason":"Insect attack on crop leaves",
"life":"Damage spreads within 7-10 days",
"insurance":"Low chance"
},

"healthy":{
"reason":"No visible crop damage",
"life":"Normal crop growth",
"insurance":"Not required"
}

}
soil_suggestion = {

"drought":"Use drip irrigation and drought resistant soil",

"flood":"Improve drainage system in the land",

"pest":"Use organic pesticides",

"healthy":"Maintain same soil condition"
}

# SAME CNN architecture used in training
class CNN(nn.Module):

    def __init__(self):
        super(CNN,self).__init__()

        self.conv1 = nn.Conv2d(3,16,3)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(16,32,3)

        self.fc1 = nn.Linear(32*30*30,128)
        self.fc2 = nn.Linear(128,4)

    def forward(self,x):

        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))

        x = x.view(x.size(0),-1)

        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# create model
model = CNN()

# load trained weights
model.load_state_dict(torch.load("crop_model.pth", map_location="cpu"))

model.eval()

# ---------------- LOGIN ----------------

@app.route("/", methods=["GET","POST"])
def login():

    if request.method == "POST":

        mobile = request.form["mobile"]
        password = request.form["password"]

        # 🔥 Officer login
        if mobile == "admin" and password == "admin123":
            return redirect("/officer")

        # 👨‍🌾 Farmer login
        con = get_db()
        cur = con.cursor()

        cur.execute("SELECT * FROM farmers WHERE mobile=? AND password=?", (mobile,password))
        user = cur.fetchone()

        if user:
            return redirect("/upload")
        else:
            return "Invalid Login"

    return render_template("login.html")


# ---------------- REGISTER ----------------

@app.route("/register", methods=["GET","POST"])
def register():

    if request.method == "POST":

        data = (
            request.form["name"],
            request.form["father_name"],
            request.form["mobile"],
            request.form["aadhaar"],
            request.form["village"],
            request.form["taluk"],
            request.form["district"],
            request.form["state"],
            request.form["patta_no"],
            request.form["survey_no"],
            request.form["land_area"],
            request.form["crop_name"],
            request.form["sowing_date"],
            request.form["season"],
            request.form["bank_name"],
            request.form["account_no"],
            request.form["ifsc"],
            request.form["password"]
        )

        con = get_db()
        cur = con.cursor()

        cur.execute("""
        INSERT INTO farmers
        (name,father_name,mobile,aadhaar,village,taluk,district,state,
        patta_no,survey_no,land_area,crop_name,sowing_date,season,
        bank_name,account_no,ifsc,password)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, data)

        con.commit()

        return redirect(url_for("login"))

    return render_template("register.html")


# ---------------- IMAGE UPLOAD ----------------

from werkzeug.utils import secure_filename
def highlight_damage(image_path):

    img = cv2.imread(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray,(5,5),0)

    edges = cv2.Canny(blur,50,150)

    contours,_ = cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:

        x,y,w,h = cv2.boundingRect(cnt)

        if w*h > 500:

            cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),2)

    cv2.imwrite(image_path,img)

@app.route("/upload", methods=["GET","POST"])
def upload():

    if request.method == "POST":

        farmer_name = request.form.get("farmer_name")
        crop_type = request.form.get("crop_type")

        image = request.files["crop_image"]
        filename = secure_filename(image.filename)

        path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        image.save(path)
        highlight_damage(path)

        # -------- AI Prediction --------

        img = Image.open(path).convert("RGB")
        img = transform(img).unsqueeze(0)

        with torch.no_grad():

            output = model(img)

            prob = torch.softmax(output, dim=1)

            pred = torch.argmax(prob,1).item()

            confidence = round(prob[0][pred].item()*100,2)

        damage_type = classes[pred]

        # -------- Additional Info --------

        info = damage_info[damage_type]

        reason = info["reason"]

        life = info["life"]

        insurance = info["insurance"]

        soil = soil_suggestion[damage_type]

        description = "AI detected " + damage_type + " damage"

        # -------- Save to Database --------

        con = get_db()
        cur = con.cursor()

        cur.execute("""
INSERT INTO crop_reports
(farmer_name,crop_type,damage_type,image_path,description)
VALUES (?,?,?,?,?)
""",(farmer_name,crop_type,damage_type,filename,description))
        con.commit()

        # -------- RESULT PAGE --------

        return render_template(
            "result.html",
            image=filename,
            damage=damage_type,
            confidence=confidence,
            reason=reason,
            life=life,
            insurance=insurance,
            soil=soil
        )

    return render_template("upload.html")
@app.route("/officer")
def officer_dashboard():

    con = get_db()
    cur = con.cursor()

    cur.execute("SELECT * FROM crop_reports")
    data = cur.fetchall()

    return render_template("officer_dashboard.html", data=data)
@app.route("/view/<int:id>")
def view(id):

    con = get_db()
    cur = con.cursor()

    # crop report
    cur.execute("SELECT * FROM crop_reports WHERE id=?", (id,))
    report = cur.fetchone()

    # farmer details (name மூலம் match)
    cur.execute("SELECT * FROM farmers WHERE name=?", (report[1],))
    farmer = cur.fetchone()

    return render_template("view.html", report=report, farmer=farmer)
@app.route("/approve/<int:id>")
def approve(id):

    con = get_db()
    cur = con.cursor()

    # get report
    cur.execute("SELECT * FROM crop_reports WHERE id=?", (id,))
    report = cur.fetchone()

    name = report[1]
    crop = report[2]

    # update status
    cur.execute("UPDATE crop_reports SET status='APPROVED' WHERE id=?", (id,))
    con.commit()

    print(f"📩 SMS: Dear {name}, your {crop} crop insurance is APPROVED ✅")

    return "Approved + SMS Sent"
@app.route("/reject/<int:id>")
def reject(id):

    con = get_db()
    cur = con.cursor()

    cur.execute("SELECT * FROM crop_reports WHERE id=?", (id,))
    report = cur.fetchone()

    name = report[1]
    crop = report[2]

    cur.execute("UPDATE crop_reports SET status='REJECTED' WHERE id=?", (id,))
    con.commit()

    print(f"📩 SMS: Dear {name}, your {crop} crop insurance is REJECTED ❌")

    return "Rejected + SMS Sent"
@app.route("/download")
def download_report():

    # sample data (later dynamic pass பண்ணலாம்)
    damage = request.args.get("damage")
    confidence = request.args.get("confidence")
    reason = request.args.get("reason")
    life = request.args.get("life")
    insurance = request.args.get("insurance")
    soil = request.args.get("soil")
    image = request.args.get("image")

    file_path = "report.pdf"

    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()

    content = []

    content.append(Paragraph("🌾 CROPIC - AI Crop Damage Report", styles["Title"]))
    content.append(Spacer(1,20))

    content.append(Paragraph(f"Damage Type: {damage}", styles["Normal"]))
    content.append(Paragraph(f"Confidence: {confidence}%", styles["Normal"]))
    content.append(Paragraph(f"Reason: {reason}", styles["Normal"]))
    content.append(Paragraph(f"Crop Survival: {life}", styles["Normal"]))
    content.append(Paragraph(f"Insurance Chance: {insurance}", styles["Normal"]))
    content.append(Paragraph(f"Soil Suggestion: {soil}", styles["Normal"]))

    content.append(Spacer(1,20))

    # add image
    try:
        img_path = os.path.join(app.config["UPLOAD_FOLDER"], image)
        content.append(RLImage(img_path, width=200, height=200))
    except:
        pass

    doc.build(content)

    return send_file(file_path, as_attachment=True)
@app.route("/check")
def check():
    con = get_db()
    cur = con.cursor()

    cur.execute("SELECT * FROM crop_reports")
    data = cur.fetchall()

    return str(data)




# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=True)