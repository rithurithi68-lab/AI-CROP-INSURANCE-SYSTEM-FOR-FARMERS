import sqlite3

con = sqlite3.connect("database.db")
cur = con.cursor()

# Farmers table
cur.execute("""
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

# Crop reports table
cur.execute("""
CREATE TABLE IF NOT EXISTS crop_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    farmer_name TEXT,
    crop_type TEXT,
    damage_type TEXT,
    image_path TEXT,
    description TEXT
)
""")

con.commit()
con.close()

print("✅ Database and tables created successfully")
import sqlite3

con = sqlite3.connect("users.db")
cur = con.cursor()

try:
    cur.execute("ALTER TABLE crop_reports ADD COLUMN status TEXT DEFAULT 'Pending'")
except:
    pass

try:
    cur.execute("ALTER TABLE crop_reports ADD COLUMN officer_remark TEXT")
except:
    pass

con.commit()
con.close()

print("Table Updated Successfully ✅")
