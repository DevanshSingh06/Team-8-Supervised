"""Synthetic student and achievement dataset seeder for demo/handover."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

from src.database.crud import create_achievement, list_achievements_for_student
from src.database.db import (
    connect_database,
    initialize_database,
    resolve_database_path,
)
from src.duplicate.duplicate_detector import find_duplicate
from src.extraction.information_extractor import extract_information
from src.ml.predict import predict_achievement


class SyntheticStudent(TypedDict):
    student_id: str
    student_name: str


class SyntheticAchievement(TypedDict):
    student_id: str
    title: str
    raw_text: str


SYNTHETIC_STUDENTS: tuple[SyntheticStudent, ...] = (
    {"student_id": "12547888", "student_name": "Aarav Sharma"},
    {"student_id": "12547889", "student_name": "Diya Patel"},
    {"student_id": "12547890", "student_name": "Rohan Verma"},
    {"student_id": "12547901", "student_name": "Ananya Nair"},
    {"student_id": "12547912", "student_name": "Kabir Mehta"},
    {"student_id": "12410234", "student_name": "Sneha Iyer"},
    {"student_id": "12410245", "student_name": "Vikram Reddy"},
    {"student_id": "12410268", "student_name": "Priya Kulkarni"},
    {"student_id": "12309812", "student_name": "Arjun Deshmukh"},
    {"student_id": "12309834", "student_name": "Meera Krishnan"},
    {"student_id": "12309856", "student_name": "Siddharth Joshi"},
    {"student_id": "12601122", "student_name": "Neha Gupta"},
    {"student_id": "12601145", "student_name": "Ishaan Malhotra"},
    {"student_id": "12601178", "student_name": "Kavya Menon"},
    {"student_id": "12510422", "student_name": "Aditya Rao"},
)

SYNTHETIC_ACHIEVEMENTS: tuple[SyntheticAchievement, ...] = (
    {
        "student_id": "12547888",
        "title": "Campus Transit Alert — GreenTech Hackathon",
        "raw_text": (
            "Title: Campus Transit Alert\n"
            "At the 24-hour GreenTech Hackathon on March 14, 2026, our team won first place "
            "for building a real-time campus shuttle tracker prototype. "
            "The event was hosted by Northstar University."
        ),
    },
    {
        "student_id": "12547888",
        "title": "Microsoft Azure Fundamentals Certification",
        "raw_text": (
            "Title: Microsoft Azure Fundamentals Certification\n"
            "I earned the Microsoft Azure Fundamentals certification after passing the cloud "
            "computing exam on January 22, 2026, issued by Microsoft Learn."
        ),
    },
    {
        "student_id": "12547888",
        "title": "Campus Bus Arrival Dashboard Semester Project",
        "raw_text": (
            "Title: Campus Bus Arrival Dashboard\n"
            "I built a campus bus arrival dashboard using Python and public transit data "
            "as my semester software engineering project in November 2025."
        ),
    },
    {
        "student_id": "12547889",
        "title": "Low-Cost Air Quality Sensing Research Paper",
        "raw_text": (
            "Title: Low-Cost Air Quality Sensing Network\n"
            "I co-authored a peer-reviewed research paper on low-cost air quality sensing "
            "published in the Journal of Student Engineering Research on February 10, 2026, "
            "presented at the National Undergraduate Research Conference."
        ),
    },
    {
        "student_id": "12547889",
        "title": "Machine Learning Feature Engineering Workshop",
        "raw_text": (
            "Title: Machine Learning Feature Engineering Workshop\n"
            "I completed a two-day hands-on machine learning workshop covering feature "
            "engineering and model evaluation on October 18, 2025, organized by IEEE Student Chapter."
        ),
    },
    {
        "student_id": "12547890",
        "title": "Inter-College Autonomous Robotics Competition",
        "raw_text": (
            "Title: Autonomous Rover Navigation\n"
            "Our robotics team earned a finalist award at the inter-college autonomous "
            "vehicle competition on April 5, 2026, hosted by National Institute of Robotics."
        ),
    },
    {
        "student_id": "12547890",
        "title": "Summer Software Engineering Internship at Northstar Digital",
        "raw_text": (
            "Title: Software Engineering Internship\n"
            "I completed an eight-week software engineering internship at Northstar Digital "
            "from May 15, 2025, helping build and test a student portal."
        ),
    },
    {
        "student_id": "12547901",
        "title": "Portable Soil Moisture Sensor Patent",
        "raw_text": (
            "Title: Portable Soil Moisture Sensor System\n"
            "Our engineering team is listed as co-inventors on a patent application for a "
            "low-cost portable soil moisture sensor filed on December 4, 2025, "
            "sponsored by Campus Innovation Cell."
        ),
    },
    {
        "student_id": "12547901",
        "title": "CityCode Student Hackathon Mobile App",
        "raw_text": (
            "Title: QueueEase Campus App\n"
            "I participated in the CityCode Hackathon on February 20, 2026 and won runner up "
            "for building a student cafeteria queue monitor mobile app."
        ),
    },
    {
        "student_id": "12547912",
        "title": "Google Data Analytics Professional Certificate",
        "raw_text": (
            "Title: Google Data Analytics Professional Certificate\n"
            "I completed the Google Data Analytics Professional Certificate, including the "
            "capstone data visualization project, awarded by Coursera on August 12, 2025."
        ),
    },
    {
        "student_id": "12547912",
        "title": "Regional Mathematics Olympiad Second Place",
        "raw_text": (
            "Title: Regional Mathematics Olympiad\n"
            "I placed second place in the Regional Mathematics Olympiad after competing in the "
            "senior division on January 19, 2026, organized by State Mathematical Society."
        ),
    },
    {
        "student_id": "12410234",
        "title": "Crop Disease Classification Research Publication",
        "raw_text": (
            "Title: Deep Learning for Crop Disease Classification\n"
            "My research paper on automated crop disease classification was presented at the "
            "International Student Computing Symposium on March 28, 2026, hosted by ACM India."
        ),
    },
    {
        "student_id": "12410234",
        "title": "University Health Hackathon Best Beginner Team",
        "raw_text": (
            "Title: MedRemind Accessibility Companion\n"
            "At the University Health Hackathon on November 9, 2025, our group received "
            "the best beginner team award for a medication reminder prototype."
        ),
    },
    {
        "student_id": "12410245",
        "title": "Smart Greenhouse IoT Controller Project",
        "raw_text": (
            "Title: Smart Greenhouse Controller\n"
            "For my final-year engineering project, I designed a low-cost greenhouse "
            "controller with temperature and humidity sensors completed in April 2026."
        ),
    },
    {
        "student_id": "12410245",
        "title": "Arduino Programming Hands-On Workshop",
        "raw_text": (
            "Title: Embedded Systems and Arduino Workshop\n"
            "I attended a hands-on workshop in Arduino programming on September 14, 2025, "
            "hosted by University Electronics Club."
        ),
    },
    {
        "student_id": "12410268",
        "title": "District Athletics 800m Bronze Medal",
        "raw_text": (
            "Title: District Athletics Championship 800m\n"
            "I represented my college in the 800-meter track race and earned a bronze medal "
            "at the District Athletics Meet on February 2, 2026, organized by District Sports Council."
        ),
    },
    {
        "student_id": "12410268",
        "title": "Campus Food Bank Volunteer Leadership",
        "raw_text": (
            "Title: Campus Food Bank Volunteer Recognition\n"
            "I volunteered at the campus food bank for 40 hours during the spring term in "
            "March 2026 and received peer leadership recognition from Student Welfare Council."
        ),
    },
    {
        "student_id": "12309812",
        "title": "Water-Level Monitoring Device Patent Filing",
        "raw_text": (
            "Title: Ultrasonic Water-Level Monitoring Device\n"
            "I contributed as a co-inventor on a patent application describing a smart "
            "water-level monitoring device filed on October 25, 2025, awarded by TechTransfer Office."
        ),
    },
    {
        "student_id": "12309812",
        "title": "Data Science Internship at City Water Research Lab",
        "raw_text": (
            "Title: Data Analytics Internship\n"
            "During my summer internship at City Water Research Lab in June 2025, "
            "I cleaned sensor telemetry datasets and automated weekly quality reports."
        ),
    },
    {
        "student_id": "12309834",
        "title": "Inter-University Cultural Festival Choir Award",
        "raw_text": (
            "Title: Inter-University Cultural Festival Choir\n"
            "Our college choir won an honorable mention at the Inter-University Cultural "
            "Festival on December 14, 2025, hosted by National Youth Cultural Board."
        ),
    },
    {
        "student_id": "12309856",
        "title": "AWS Cloud Practitioner Certification",
        "raw_text": (
            "Title: AWS Certified Cloud Practitioner\n"
            "I passed the AWS Certified Cloud Practitioner certification exam on March 3, 2026, "
            "issued by Amazon Web Services."
        ),
    },
    {
        "student_id": "12601122",
        "title": "Civic Resilience Flood Dashboard Hackathon",
        "raw_text": (
            "Title: FloodWatch Civic Dashboard\n"
            "Our team won second place at the Civic Resilience Hackathon on April 11, 2026 "
            "for building a real-time flood reporting dashboard."
        ),
    },
    {
        "student_id": "12601145",
        "title": "Accessible Interface Design Journal Article",
        "raw_text": (
            "Title: Accessible Mobile Interface Patterns\n"
            "I co-authored a peer-reviewed journal article on accessible interface design "
            "published in the Proceedings of Human-Computer Interaction on January 30, 2026."
        ),
    },
    {
        "student_id": "12601178",
        "title": "UI/UX Design Internship at BrightPath Studio",
        "raw_text": (
            "Title: Product Design Internship\n"
            "I interned as a UI/UX design assistant at BrightPath Studio in July 2025 "
            "and contributed accessible wireframes for a nonprofit education portal."
        ),
    },
    {
        "student_id": "12510422",
        "title": "University Debate Competition Winner",
        "raw_text": (
            "Title: University Parliamentary Debate Competition\n"
            "I won first prize at the University Debate Competition on February 25, 2026 "
            "and advanced to the state championship, hosted by Literary Society."
        ),
    },
    {
        "student_id": "12547888",
        "title": "Campus Transit Alert — GreenTech Hackathon (Duplicate Entry)",
        "raw_text": (
            "Title: Campus Transit Alert\n"
            "At the 24-hour GreenTech Hackathon on March 14, 2026, our team won first place "
            "for building a real-time campus shuttle tracker prototype. "
            "The event was hosted by Northstar University."
        ),
    },
)


def seed_database(
    database_path: str | Path | None = None,
    *,
    force: bool = False,
) -> int:
    """Populate SQLite with synthetic students and achievements.

    Returns the number of achievements inserted.
    """
    resolved_path = resolve_database_path(database_path)
    initialize_database(resolved_path)

    connection = connect_database(resolved_path)
    try:
        existing_count = int(
            connection.execute("SELECT COUNT(*) FROM achievements").fetchone()[0]
        )
        if existing_count > 0 and not force:
            return 0
        if force:
            connection.execute("DELETE FROM achievements")
            connection.execute("DELETE FROM students")
            connection.commit()
    finally:
        connection.close()

    student_names = {
        student["student_id"]: student["student_name"]
        for student in SYNTHETIC_STUDENTS
    }

    connection = connect_database(resolved_path)
    try:
        for student in SYNTHETIC_STUDENTS:
            connection.execute(
                "INSERT OR IGNORE INTO students (student_id, student_name) VALUES (?, ?)",
                (student["student_id"], student["student_name"]),
            )
        connection.commit()
    finally:
        connection.close()

    base_timestamp = datetime(2026, 4, 15, 9, 0, tzinfo=timezone.utc)
    inserted = 0
    for index, item in enumerate(SYNTHETIC_ACHIEVEMENTS):
        student_id = item["student_id"]
        raw_text = item["raw_text"]
        prediction = predict_achievement(raw_text)
        information = extract_information(raw_text)
        existing = list_achievements_for_student(resolved_path, student_id)
        duplicate = find_duplicate(raw_text, existing)
        created_at = (base_timestamp + timedelta(hours=index * 6)).isoformat()

        create_achievement(
            resolved_path,
            student_id=student_id,
            student_name=student_names.get(student_id),
            raw_text=raw_text,
            source_type="text",
            source_filename=None,
            predicted_category=str(prediction["predicted_category"]),
            confidence=float(prediction["confidence"]),
            title=information["title"] or item["title"],
            event_name=information["event_name"],
            organization=information["organization"],
            achievement_date=information["achievement_date"],
            award_or_rank=information["award_or_rank"],
            is_duplicate=duplicate is not None,
            duplicate_of_id=duplicate.achievement_id if duplicate else None,
            created_at=created_at,
        )
        inserted += 1
    return inserted


def seed_database_if_empty(database_path: str | Path | None = None) -> int:
    """Seed the database only if it currently contains no achievements."""
    return seed_database(database_path, force=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed the SQLite database with synthetic student achievements."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Clear existing records and re-seed from scratch.",
    )
    args = parser.parse_args()
    inserted = seed_database(force=args.force)
    if inserted:
        print(f"Seeded {inserted} synthetic achievements across {len(SYNTHETIC_STUDENTS)} students.")
    else:
        print("Database already contains achievements. Use --force to re-seed.")


if __name__ == "__main__":
    main()
