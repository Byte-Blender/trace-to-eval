#!/usr/bin/env python
"""Build the SQLite sample database deterministically.

Usage: python data/make_db.py [--force]

Creates data/sample.db with five related tables and realistic (seeded) rows.
Row counts and values are stable so expected eval results are reproducible.
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "sample.db"
SEED = 42

SCHEMA = """
CREATE TABLE customers (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL UNIQUE,
    city        TEXT NOT NULL,
    country     TEXT NOT NULL,
    signup_date TEXT NOT NULL
);

CREATE TABLE products (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL,
    category TEXT NOT NULL,
    price    REAL NOT NULL
);

CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    order_date  TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('completed', 'pending', 'cancelled', 'refunded'))
);

CREATE TABLE order_items (
    id         INTEGER PRIMARY KEY,
    order_id   INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity   INTEGER NOT NULL,
    unit_price REAL NOT NULL
);

CREATE TABLE employees (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    department TEXT NOT NULL,
    title      TEXT NOT NULL,
    salary     REAL NOT NULL,
    manager_id INTEGER REFERENCES employees(id),
    hire_date  TEXT NOT NULL
);

CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_items_product ON order_items(product_id);
"""

FIRST_NAMES = [
    "Aarav", "Priya", "Liam", "Sofia", "Kenji", "Amara", "Noah", "Mei",
    "Lucas", "Zara", "Omar", "Elena", "Ravi", "Hannah", "Diego", "Nadia",
    "Ethan", "Leila", "Mateo", "Chloe", "Ivan", "Anya", "Sam", "Noor",
    "Felix", "Grace", "Tariq", "Isla", "Jonas", "Maya", "Hugo", "Sana",
    "Leo", "Nina", "Arjun", "Clara", "Oscar", "Fatima", "Ruth", "Kai",
]
LAST_NAMES = [
    "Sharma", "Patel", "Smith", "Garcia", "Tanaka", "Okafor", "Brown", "Chen",
    "Silva", "Khan", "Haddad", "Petrova", "Iyer", "Muller", "Lopez", "Rahman",
    "Johnson", "Nasser", "Rossi", "Dubois", "Novak", "Kim", "Wilson", "Ali",
]
CITIES = [
    ("Mumbai", "India"), ("Bengaluru", "India"), ("Delhi", "India"),
    ("London", "UK"), ("New York", "USA"), ("San Francisco", "USA"),
    ("Berlin", "Germany"), ("Tokyo", "Japan"), ("Toronto", "Canada"),
    ("Sydney", "Australia"), ("Lagos", "Nigeria"), ("Sao Paulo", "Brazil"),
]
PRODUCTS = [
    ("Laptop Pro 14", "Electronics", 1299.00),
    ("Wireless Mouse", "Electronics", 29.99),
    ("Mechanical Keyboard", "Electronics", 89.50),
    ("27in Monitor", "Electronics", 349.00),
    ("Noise-Cancel Headphones", "Electronics", 199.00),
    ("USB-C Hub", "Electronics", 59.95),
    ("Espresso Machine", "Home", 249.00),
    ("Cast Iron Pan", "Home", 39.00),
    ("Vacuum Cleaner", "Home", 179.00),
    ("Desk Lamp", "Home", 45.00),
    ("Ergonomic Chair", "Furniture", 399.00),
    ("Standing Desk", "Furniture", 549.00),
    ("Bookshelf", "Furniture", 129.00),
    ("Running Shoes", "Sports", 119.00),
    ("Yoga Mat", "Sports", 35.00),
    ("Dumbbell Set", "Sports", 89.00),
    ("Water Bottle", "Sports", 19.99),
    ("Mystery Novel", "Books", 14.99),
    ("SQL Fundamentals", "Books", 42.00),
    ("Data Engineering Guide", "Books", 55.00),
    ("Backpack", "Accessories", 69.00),
    ("Sunglasses", "Accessories", 49.00),
    ("Leather Wallet", "Accessories", 39.00),
    ("Phone Case", "Accessories", 15.00),
    ("Smart Watch", "Electronics", 229.00),
    ("Bluetooth Speaker", "Electronics", 79.00),
    ("Coffee Grinder", "Home", 89.00),
    ("Office Chair Mat", "Furniture", 59.00),
    ("Tennis Racket", "Sports", 149.00),
    ("Cookbook Collection", "Books", 65.00),
]
DEPARTMENTS = [
    ("Engineering", ["Software Engineer", "Senior Engineer", "Engineering Manager"]),
    ("Sales", ["Sales Rep", "Account Executive", "Sales Manager"]),
    ("Support", ["Support Agent", "Support Lead", "Support Manager"]),
    ("Data", ["Data Analyst", "Data Engineer", "Data Science Manager"]),
]


def _rand_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def build(force: bool = False) -> Path:
    if DB_PATH.exists() and not force:
        print(f"{DB_PATH} already exists (use --force to rebuild)")
        return DB_PATH
    if DB_PATH.exists():
        DB_PATH.unlink()

    rng = random.Random(SEED)
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)

        # customers: 40
        customers = []
        used_emails: set[str] = set()
        for cid in range(1, 41):
            first = rng.choice(FIRST_NAMES)
            last = rng.choice(LAST_NAMES)
            city, country = rng.choice(CITIES)
            base = f"{first.lower()}.{last.lower()}"
            email = f"{base}{cid}@example.com"
            while email in used_emails:
                email = f"{base}{cid}{rng.randint(1, 99)}@example.com"
            used_emails.add(email)
            signup = _rand_date(rng, date(2022, 1, 1), date(2024, 12, 31))
            customers.append((cid, f"{first} {last}", email, city, country, signup.isoformat()))
        conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?)", customers)

        # products: 30
        products = [(pid, name, cat, price) for pid, (name, cat, price) in enumerate(PRODUCTS, 1)]
        conn.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

        # orders: 120; customer 7 and 19 have no orders on purpose
        no_order_customers = {7, 19}
        eligible = [c for c in range(1, 41) if c not in no_order_customers]
        statuses = ["completed"] * 6 + ["pending"] * 2 + ["cancelled"] + ["refunded"]
        orders = []
        for oid in range(1, 121):
            cust = rng.choice(eligible)
            odate = _rand_date(rng, date(2023, 1, 1), date(2025, 12, 31))
            orders.append((oid, cust, odate.isoformat(), rng.choice(statuses)))
        conn.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)

        # order_items: ~300; some products never ordered, some orders multi-item
        never_ordered = {29, 30}
        item_id = 1
        items = []
        for oid in range(1, 121):
            n_items = rng.choices([1, 2, 3, 4], weights=[50, 30, 15, 5])[0]
            chosen = rng.sample([p for p in range(1, 31) if p not in never_ordered], n_items)
            for pid in chosen:
                qty = rng.choices([1, 2, 3, 5], weights=[60, 25, 10, 5])[0]
                price = dict((p[0], p[3]) for p in products)[pid]
                items.append((item_id, oid, pid, qty, price))
                item_id += 1
        conn.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)

        # employees: 12 with a small hierarchy
        employees = []
        eid = 1
        for dept, titles in DEPARTMENTS:
            manager_id = None
            for t_idx, title in enumerate(titles):
                hire = _rand_date(rng, date(2019, 1, 1), date(2024, 6, 30))
                salary = round(rng.uniform(55_000, 95_000) if t_idx == 0 else
                               rng.uniform(90_000, 130_000) if t_idx == 1 else
                               rng.uniform(120_000, 170_000), 2)
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
                if t_idx == 2:
                    manager_id = None
                elif t_idx == 1:
                    manager_id = eid + 1  # the manager inserted right after
                employees.append((eid, name, dept, title, salary, manager_id, hire.isoformat()))
                eid += 1
        conn.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?)", employees)

        conn.commit()
        counts = {
            t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("customers", "products", "orders", "order_items", "employees")
        }
    finally:
        conn.close()

    print(f"Built {DB_PATH}")
    for table, n in counts.items():
        print(f"  {table:<12} {n:>4} rows")
    return DB_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild if the DB already exists")
    args = parser.parse_args()
    build(force=args.force)
