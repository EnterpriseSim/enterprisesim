"""
EnterpriseSim Deterministic Company Generator (Northstar Commerce).

Orchestrates synthetic enterprise data generation across 22 domain tables adhering to
strict topological DAG dependency ordering, two-phase circular foreign key resolution,
integer-pure PRNG streams, double-entry ledger balancing, and chunked bulk asyncpg insertion.
"""

from __future__ import annotations

import datetime
import logging
from decimal import Decimal
from typing import Any

from sqlalchemy import insert, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from enterprisesim.config import settings
from enterprisesim.core.database import get_engine, get_session_factory, init_db
from enterprisesim.core.models import (
    AddressType,
    Base,
    BillingInterval,
    CommentAuthorType,
    Customer,
    CustomerAddress,
    CustomerStatus,
    CustomerTier,
    Department,
    Employee,
    EmployeeStatus,
    EngineeringTask,
    EngineeringTaskStatus,
    FulfillmentOrder,
    FulfillmentStatus,
    IncidentSeverity,
    IncidentStatus,
    InventoryLevel,
    Invoice,
    InvoiceStatus,
    ITIncident,
    ITService,
    LedgerAccount,
    LedgerAccountType,
    LedgerEntry,
    LedgerEntryType,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentMethod,
    PaymentStatus,
    Product,
    PurchaseOrder,
    PurchaseOrderStatus,
    Refund,
    RefundStatus,
    ServiceStatus,
    ServiceTier,
    Subscription,
    SubscriptionPlan,
    SubscriptionStatus,
    SupportTicket,
    TicketCategory,
    TicketComment,
    TicketPriority,
    TicketStatus,
    Warehouse,
)
from enterprisesim.generator.profiles import ProfileConfig, get_profile
from enterprisesim.generator.seed_tree import SeedTree
from enterprisesim.generator.validator import CompanyValidator

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 3000

# Fixed reference epoch for deterministic datetime generation
EPOCH_START = datetime.datetime(2025, 1, 1, 0, 0, 0, tzinfo=datetime.UTC)
EPOCH_END = datetime.datetime(2025, 6, 30, 23, 59, 59, tzinfo=datetime.UTC)

# 18 Domain tables with auto-increment serial primary keys
TABLES_WITH_SERIAL_PKS: list[tuple[str, str]] = [
    ("employees", "employee_id"),
    ("customers", "customer_id"),
    ("customer_addresses", "address_id"),
    ("subscriptions", "subscription_id"),
    ("orders", "order_id"),
    ("order_items", "order_item_id"),
    ("warehouses", "warehouse_id"),
    ("products", "product_id"),
    ("inventory_levels", "inventory_id"),
    ("fulfillment_orders", "fulfillment_id"),
    ("purchase_orders", "po_id"),
    ("invoices", "invoice_id"),
    ("payments", "payment_id"),
    ("refunds", "refund_id"),
    ("ledger_entries", "entry_id"),
    ("support_tickets", "ticket_id"),
    ("ticket_comments", "comment_id"),
    ("it_incidents", "incident_id"),
]

# Static Corporate Departments
STATIC_DEPARTMENTS: list[dict[str, Any]] = [
    {"department_id": "ENG", "name": "Engineering & Platform", "budget_code": "BUDGET-ENG-2026"},
    {
        "department_id": "IT_OPS",
        "name": "Information Technology Operations",
        "budget_code": "BUDGET-IT-2026",
    },
    {"department_id": "FIN", "name": "Finance & Accounting", "budget_code": "BUDGET-FIN-2026"},
    {
        "department_id": "SALES",
        "name": "Sales & Order Operations",
        "budget_code": "BUDGET-SALES-2026",
    },
    {
        "department_id": "INV",
        "name": "Inventory & Global Logistics",
        "budget_code": "BUDGET-INV-2026",
    },
    {
        "department_id": "SUPPORT",
        "name": "Customer Experience & Support",
        "budget_code": "BUDGET-SUP-2026",
    },
]

# Strategic Warehouses
STATIC_WAREHOUSES: list[dict[str, Any]] = [
    {
        "warehouse_id": 1,
        "code": "WH-EAST",
        "name": "Northstar Eastern Hub",
        "location_city": "Newark",
        "location_state": "NJ",
        "capacity_limit": 500_000,
    },
    {
        "warehouse_id": 2,
        "code": "WH-CENTRAL",
        "name": "Northstar Midwest Logistics Center",
        "location_city": "Chicago",
        "location_state": "IL",
        "capacity_limit": 750_000,
    },
    {
        "warehouse_id": 3,
        "code": "WH-WEST",
        "name": "Northstar Pacific Distribution Facility",
        "location_city": "Oakland",
        "location_state": "CA",
        "capacity_limit": 600_000,
    },
]

# Standard Chart of Accounts (COA)
STATIC_LEDGER_ACCOUNTS: list[dict[str, Any]] = [
    {
        "account_id": "1010-CASH",
        "account_name": "Operating Cash & Checking Account",
        "account_type": LedgerAccountType.ASSET,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "1200-AR",
        "account_name": "Accounts Receivable",
        "account_type": LedgerAccountType.ASSET,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "1400-INVENTORY",
        "account_name": "Merchandise Inventory Asset",
        "account_type": LedgerAccountType.ASSET,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "2010-AP",
        "account_name": "Accounts Payable to Suppliers",
        "account_type": LedgerAccountType.LIABILITY,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "2020-TAX-PAYABLE",
        "account_name": "Accrued Sales Tax Payable",
        "account_type": LedgerAccountType.LIABILITY,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "3010-RETAINED-EARNINGS",
        "account_name": "Retained Earnings",
        "account_type": LedgerAccountType.EQUITY,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "4010-SALES-REVENUE",
        "account_name": "Product Sales Gross Revenue",
        "account_type": LedgerAccountType.REVENUE,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "4020-SUBSCRIPTION-REVENUE",
        "account_name": "Subscription Recurring Revenue",
        "account_type": LedgerAccountType.REVENUE,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "5010-COGS",
        "account_name": "Cost of Goods Sold",
        "account_type": LedgerAccountType.EXPENSE,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "5020-SHIPPING-EXPENSE",
        "account_name": "Fulfillment & Freight Expense",
        "account_type": LedgerAccountType.EXPENSE,
        "balance": Decimal("0.00"),
    },
    {
        "account_id": "5030-REFUNDS-ALLOWANCE",
        "account_name": "Customer Refunds & Returns",
        "account_type": LedgerAccountType.EXPENSE,
        "balance": Decimal("0.00"),
    },
]

# Static IT Services (12 catalog definitions across 3 tiers)
STATIC_IT_SERVICES: list[dict[str, Any]] = [
    {
        "service_id": "svc-order-api",
        "name": "Order Management & Checkout API",
        "tier": ServiceTier.TIER_1_CRITICAL,
    },
    {
        "service_id": "svc-payment-gw",
        "name": "Payment Gateway & Settlement Service",
        "tier": ServiceTier.TIER_1_CRITICAL,
    },
    {
        "service_id": "svc-inventory-db",
        "name": "Real-Time Inventory Ledger Database",
        "tier": ServiceTier.TIER_1_CRITICAL,
    },
    {
        "service_id": "svc-auth",
        "name": "Customer & Employee Identity Authority",
        "tier": ServiceTier.TIER_1_CRITICAL,
    },
    {
        "service_id": "svc-catalog-search",
        "name": "Product Catalog & Search Engine",
        "tier": ServiceTier.TIER_2_CORE,
    },
    {
        "service_id": "svc-shipping-broker",
        "name": "Fulfillment & Carrier Dispatch Broker",
        "tier": ServiceTier.TIER_2_CORE,
    },
    {
        "service_id": "svc-notification",
        "name": "Customer Notification & Email Dispatcher",
        "tier": ServiceTier.TIER_2_CORE,
    },
    {
        "service_id": "svc-billing-engine",
        "name": "Recurring Billing & Invoice Pipeline",
        "tier": ServiceTier.TIER_2_CORE,
    },
    {
        "service_id": "svc-analytics-pipeline",
        "name": "Event Stream Analytics Pipeline",
        "tier": ServiceTier.TIER_3_INTERNAL,
    },
    {
        "service_id": "svc-support-portal",
        "name": "Omnichannel Customer Support Portal",
        "tier": ServiceTier.TIER_3_INTERNAL,
    },
    {
        "service_id": "svc-reporting",
        "name": "Financial & Regulatory Reporting Engine",
        "tier": ServiceTier.TIER_3_INTERNAL,
    },
    {
        "service_id": "svc-ci-runner",
        "name": "Engineering CI/CD Build Cluster",
        "tier": ServiceTier.TIER_3_INTERNAL,
    },
]

# Realistic Name Corpus
FIRST_NAMES = [
    "James",
    "Mary",
    "Robert",
    "Patricia",
    "John",
    "Jennifer",
    "Michael",
    "Linda",
    "David",
    "Elizabeth",
    "William",
    "Barbara",
    "Richard",
    "Susan",
    "Joseph",
    "Jessica",
    "Thomas",
    "Sarah",
    "Charles",
    "Karen",
    "Christopher",
    "Nancy",
    "Daniel",
    "Lisa",
    "Matthew",
    "Betty",
    "Anthony",
    "Margaret",
    "Mark",
    "Sandra",
    "Donald",
    "Ashley",
    "Steven",
    "Kimberly",
    "Paul",
    "Emily",
    "Andrew",
    "Donna",
    "Joshua",
    "Michelle",
    "Kenneth",
    "Carol",
    "Kevin",
    "Amanda",
    "Brian",
    "Dorothy",
    "George",
    "Melissa",
    "Timothy",
    "Deborah",
    "Ronald",
    "Stephanie",
    "Edward",
    "Rebecca",
    "Jason",
    "Sharon",
    "Jeffrey",
    "Laura",
    "Ryan",
    "Cynthia",
    "Jacob",
    "Kathleen",
    "Gary",
    "Amy",
    "Nicholas",
    "Angela",
    "Eric",
    "Shirley",
    "Jonathan",
    "Anna",
    "Stephen",
    "Brenda",
    "Larry",
    "Pamela",
    "Justin",
    "Emma",
    "Scott",
    "Nicole",
    "Brandon",
    "Helen",
    "Benjamin",
    "Samantha",
    "Samuel",
    "Katherine",
    "Gregory",
    "Christine",
    "Alexander",
    "Debra",
    "Patrick",
    "Rachel",
    "Frank",
    "Carolyn",
    "Raymond",
    "Janet",
    "Jack",
    "Maria",
    "Dennis",
    "Heather",
    "Jerry",
    "Diane",
    "Tyler",
    "Julie",
    "Aaron",
    "Joyce",
]

LAST_NAMES = [
    "Smith",
    "Johnson",
    "Williams",
    "Brown",
    "Jones",
    "Garcia",
    "Miller",
    "Davis",
    "Rodriguez",
    "Martinez",
    "Hernandez",
    "Lopez",
    "Gonzalez",
    "Wilson",
    "Anderson",
    "Thomas",
    "Taylor",
    "Moore",
    "Jackson",
    "Martin",
    "Lee",
    "Perez",
    "Thompson",
    "White",
    "Harris",
    "Sanchez",
    "Clark",
    "Ramirez",
    "Lewis",
    "Robinson",
    "Walker",
    "Young",
    "Allen",
    "King",
    "Wright",
    "Scott",
    "Torres",
    "Nguyen",
    "Hill",
    "Flores",
    "Green",
    "Adams",
    "Nelson",
    "Baker",
    "Hall",
    "Rivera",
    "Campbell",
    "Mitchell",
    "Carter",
    "Roberts",
    "Gomez",
    "Phillips",
    "Evans",
    "Turner",
    "Diaz",
    "Parker",
    "Cruz",
    "Edwards",
    "Collins",
    "Reyes",
    "Stewart",
    "Morris",
    "Morales",
    "Murphy",
    "Cook",
    "Rogers",
    "Gutierrez",
    "Ortiz",
    "Morgan",
    "Cooper",
    "Peterson",
    "Bailey",
    "Reed",
    "Kelly",
    "Howard",
    "Ramos",
    "Kim",
    "Cox",
    "Ward",
    "Richardson",
    "Watson",
    "Brooks",
    "Chavez",
    "Wood",
    "James",
    "Bennett",
    "Gray",
    "Mendoza",
    "Ruiz",
    "Hughes",
    "Price",
    "Alvarez",
    "Castillo",
    "Sanders",
    "Patel",
    "Myers",
]

# US Geographic addresses
CITIES_STATES = [
    ("Seattle", "WA", "98101"),
    ("Portland", "OR", "97201"),
    ("San Francisco", "CA", "94102"),
    ("Los Angeles", "CA", "90001"),
    ("San Diego", "CA", "92101"),
    ("Denver", "CO", "80201"),
    ("Austin", "TX", "78701"),
    ("Dallas", "TX", "75201"),
    ("Houston", "TX", "77001"),
    ("Chicago", "IL", "60601"),
    ("Minneapolis", "MN", "55401"),
    ("Boston", "MA", "02101"),
    ("New York", "NY", "10001"),
    ("Philadelphia", "PA", "19101"),
    ("Atlanta", "GA", "30301"),
    ("Miami", "FL", "33101"),
    ("Phoenix", "AZ", "85001"),
    ("Salt Lake City", "UT", "84101"),
    ("Nashville", "TN", "37201"),
    ("Charlotte", "NC", "28201"),
]

STREET_NAMES = [
    "Market St",
    "Main St",
    "Broadway",
    "Oak St",
    "Pine St",
    "Maple Ave",
    "Cedar St",
    "Elm St",
    "Washington Blvd",
    "Park Ave",
    "Lakeview Dr",
    "Sunset Blvd",
    "Highland Ave",
    "Spring St",
    "Chestnut St",
    "Lincoln Way",
]

# Retail Product Categories
PRODUCT_CATEGORIES = [
    (
        "Electronics",
        "ELE",
        [
            ("Wireless Noise-Cancelling Headphones", 4500, 8999),
            ("Ultra-Slim 4K Monitor 27-inch", 14000, 24999),
            ("Mechanical Gaming Keyboard RGB", 3800, 7999),
            ("USB-C Multi-Port Thunderbolt Dock", 3200, 6999),
            ("Compact Ergonomic Bluetooth Mouse", 1500, 3499),
            ("True Wireless Earbuds with ANC", 2800, 5999),
            ("Smart Fitness Tracker Band", 2200, 4999),
            ("Fast Magnetic Wireless Charger 15W", 1200, 2999),
            ("Portable External SSD 1TB NVMe", 5500, 10999),
            ("1080p Streaming HD Webcam with Mic", 2400, 4999),
        ],
    ),
    (
        "Apparel",
        "APP",
        [
            ("Classic Organic Cotton Crewneck Tee", 900, 2499),
            ("Merino Wool Everyday Sweater", 3800, 8999),
            ("Waterproof Breathable Shell Jacket", 6500, 14999),
            ("Flex-Denim Slim Fit Jeans", 2600, 6499),
            ("All-Weather Trail Running Shoes", 4800, 11999),
            ("Thermal Base Layer Top", 1600, 3999),
            ("Performance Activewear Joggers", 2200, 5499),
            ("Packable Lightweight Down Vest", 3900, 8999),
            ("UV Protection Outdoor Sun Hat", 1100, 2799),
            ("Moisture-Wicking Athletic Socks 3-Pack", 650, 1899),
        ],
    ),
    (
        "Home & Kitchen",
        "HOM",
        [
            ("Precision Espresso & Coffee Machine", 18500, 39999),
            ("Pre-Seasoned Cast Iron Skillet 12-inch", 1800, 3999),
            ("Smart HEPA Air Purifier 500sqft", 5800, 12999),
            ("Ergonomic Mesh Lumbar Task Chair", 12000, 25999),
            ("Stainless Steel Chef Knife 8-inch", 2400, 5999),
            ("Non-Stick Ceramic Cookware 10-Piece Set", 8500, 19999),
            ("Vacuum-Insulated Food Thermos 24oz", 1200, 2999),
            ("Ultrasonic Cool Mist Humidifier", 2100, 4999),
            ("Dimmable LED Architect Desk Lamp", 1900, 4499),
            ("Organic Linen Bed Sheet King Set", 5500, 13999),
        ],
    ),
    (
        "Beauty & Personal Care",
        "BEA",
        [
            ("Gentle Hydrating Facial Cleanser", 750, 1999),
            ("Antioxidant Vitamin C Daily Serum", 1600, 4299),
            ("Sonic Electric Toothbrush with Timer", 3200, 7499),
            ("Mineral Broad Spectrum Sunscreen SPF50", 950, 2499),
            ("Deep Conditioning Argan Hair Mask", 850, 2299),
            ("Natural Exfoliating Coffee Body Scrub", 650, 1799),
            ("Ceramide Moisture Barrier Cream", 1100, 2999),
            ("Nourishing Botanical Facial Oil", 1400, 3699),
        ],
    ),
    (
        "Sports & Outdoors",
        "SPO",
        [
            ("Vacuum Insulated Stainless Flask 32oz", 1100, 2999),
            ("High-Density Eco-Friendly Yoga Mat", 1800, 4499),
            ("Ultralight Carbon Fiber Trekking Poles", 3500, 7999),
            ("4-Person Weatherproof Camping Tent", 8500, 18999),
            ("Compact Folding Camping Camp Chair", 2200, 5299),
            ("Waterproof Dry Bag Backpack 30L", 1500, 3699),
            ("Adjustable Quick-Select Dumbbell 50lb", 11000, 24999),
            ("Polarized Lightweight Sport Sunglasses", 1900, 4999),
        ],
    ),
]


async def bulk_insert_chunked(
    session: AsyncSession,
    model: type[Base],
    records: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> int:
    """Execute high-throughput bulk insertion of record dictionaries using SQLAlchemy Core."""
    if not records:
        return 0
    total = len(records)
    for i in range(0, total, chunk_size):
        chunk = records[i : i + chunk_size]
        stmt = insert(model)
        await session.execute(stmt, chunk)
    return total


class CompanyGenerator:
    """
    Deterministic Synthetic Enterprise Generator for Northstar Commerce.

    Produces reproducible relational graph data adhering to RFC 5869 seed tree branching,
    acyclic management trees, Zipfian order heuristics, and balanced double-entry accounting.
    """

    def __init__(self, seed: int = 42, profile: str | ProfileConfig = "test"):
        self.master_seed = seed
        self.profile = get_profile(profile)
        self.seed_tree = SeedTree.from_master_seed(seed)

        # Domain-isolated PRNG streams
        self.org_rng = self.seed_tree.derive("org")
        self.catalog_rng = self.seed_tree.derive("catalog")
        self.cust_rng = self.seed_tree.derive("customers")
        self.order_rng = self.seed_tree.derive("orders")
        self.support_rng = self.seed_tree.derive("support")
        self.itops_rng = self.seed_tree.derive("itops")
        self.finance_rng = self.seed_tree.derive("finance")

    def synthesize_dataset(self) -> dict[str, list[dict[str, Any]]]:
        """
        Pure in-memory synthesis of all 22 domain table row dictionaries.
        Enables dry-run validation, unit testing, and inspection without database I/O.
        """
        p = self.profile
        data: dict[str, list[dict[str, Any]]] = {}

        # --------------------------------------------------------------------
        # 1. Departments (: head_of_department_id = None)
        # --------------------------------------------------------------------
        departments = [
            {
                "department_id": d["department_id"],
                "name": d["name"],
                "head_of_department_id": None,
                "budget_code": d["budget_code"],
            }
            for d in STATIC_DEPARTMENTS
        ]
        data["departments"] = departments

        # --------------------------------------------------------------------
        # 2. Employees (Acyclic tree hierarchy per department)
        # --------------------------------------------------------------------
        num_emp = p.num_employees
        dept_ids = [d["department_id"] for d in STATIC_DEPARTMENTS]
        num_depts = len(dept_ids)

        # Department staffing allocation
        dept_counts: dict[str, int] = dict.fromkeys(dept_ids, 1)
        remaining_emp = max(0, num_emp - num_depts)

        if remaining_emp > 0:
            # Proportional distribution weights: SALES:25, INV:25, SUPPORT:22, ENG:15, FIN:7, IT_OPS:6
            weights = {"SALES": 25, "INV": 25, "SUPPORT": 22, "ENG": 15, "FIN": 7, "IT_OPS": 6}
            for did in dept_ids:
                portion = int(round(remaining_emp * (weights[did] / 100.0)))
                dept_counts[did] += portion
            # Fix rounding drift to match exact num_employees
            current_sum = sum(dept_counts.values())
            drift = num_emp - current_sum
            dept_counts["SALES"] += drift

        employees: list[dict[str, Any]] = []
        dept_heads: dict[str, int] = {}
        emp_id_counter = 1

        for did in dept_ids:
            count = dept_counts[did]
            dept_employees: list[int] = []
            leads: list[int] = []

            for idx in range(count):
                eid = emp_id_counter
                emp_id_counter += 1
                dept_employees.append(eid)

                fname = self.org_rng.choice(FIRST_NAMES)
                lname = self.org_rng.choice(LAST_NAMES)
                email = f"{fname.lower()}.{lname.lower()}.{eid}@northstarcommerce.internal"
                hire_date = self.org_rng.date_between(
                    datetime.date(2021, 1, 1), datetime.date(2024, 12, 31)
                )

                if idx == 0:
                    # Head of Department
                    manager_id = None
                    dept_heads[did] = eid
                    role_title = f"Head of {did.replace('_', ' ').title()}"
                    status = EmployeeStatus.ACTIVE
                elif idx < min(5, count):
                    # Team Lead (reporting to Head)
                    manager_id = dept_heads[did]
                    leads.append(eid)
                    role_title = f"Senior Lead, {did.replace('_', ' ').title()}"
                    status = EmployeeStatus.ACTIVE
                else:
                    # Staff member (reporting to one of the leads or head)
                    parent_lead = self.org_rng.choice(leads) if leads else dept_heads[did]
                    manager_id = parent_lead
                    role_title = f"Specialist, {did.replace('_', ' ').title()}"
                    status = (
                        EmployeeStatus.ACTIVE
                        if self.org_rng.boolean(0.95)
                        else EmployeeStatus.ON_LEAVE
                    )

                employees.append(
                    {
                        "employee_id": eid,
                        "department_id": did,
                        "first_name": fname,
                        "last_name": lname,
                        "email": email,
                        "role_title": role_title,
                        "manager_id": manager_id,
                        "status": status,
                        "hire_date": hire_date,
                    }
                )

        data["employees"] = employees

        # --------------------------------------------------------------------
        # 3. Warehouses
        # --------------------------------------------------------------------
        num_wh = min(p.num_warehouses, len(STATIC_WAREHOUSES))
        warehouses = [STATIC_WAREHOUSES[i] for i in range(num_wh)]
        data["warehouses"] = warehouses

        # --------------------------------------------------------------------
        # 4. Products
        # --------------------------------------------------------------------
        num_prod = p.num_products
        products: list[dict[str, Any]] = []
        prod_cat_pool: list[tuple[str, str, str, int, int]] = []
        for cat_name, cat_prefix, items in PRODUCT_CATEGORIES:
            for title, cost_c, price_c in items:
                prod_cat_pool.append((cat_name, cat_prefix, title, cost_c, price_c))

        for pid in range(1, num_prod + 1):
            base = prod_cat_pool[(pid - 1) % len(prod_cat_pool)]
            cat_name, cat_prefix, base_title, base_cost_c, base_price_c = base

            variation = (pid - 1) // len(prod_cat_pool)
            title = f"{base_title} (Gen {variation + 1})" if variation > 0 else base_title
            sku = f"SKU-{cat_prefix}-{pid:05d}"

            # Margin calculation ensuring retail_price > unit_cost >= 0
            cost_c = max(100, base_cost_c + ((pid * 13) % 200))
            price_c = max(cost_c + 200, base_price_c + ((pid * 17) % 500))
            unit_cost = Decimal(f"{cost_c // 100}.{cost_c % 100:02d}")
            retail_price = Decimal(f"{price_c // 100}.{price_c % 100:02d}")

            products.append(
                {
                    "product_id": pid,
                    "sku": sku,
                    "title": title,
                    "category": cat_name,
                    "unit_cost": unit_cost,
                    "retail_price": retail_price,
                    "reorder_threshold": 20,
                    "reorder_quantity": 100,
                    "created_at": EPOCH_START,
                }
            )
        data["products"] = products

        # --------------------------------------------------------------------
        # 5. Inventory Levels (Products x Warehouses; OMIT available_qty!)
        # --------------------------------------------------------------------
        inventory_levels: list[dict[str, Any]] = []
        inv_id = 1
        for prod in products:
            for wh in warehouses:
                on_hand = self.catalog_rng.randint(60, 500)
                reserved = int(on_hand * 0.04)
                allocated = int((on_hand - reserved) * 0.03)

                inventory_levels.append(
                    {
                        "inventory_id": inv_id,
                        "product_id": prod["product_id"],
                        "warehouse_id": wh["warehouse_id"],
                        "on_hand_qty": on_hand,
                        "reserved_qty": reserved,
                        "allocated_qty": allocated,
                    }
                )
                inv_id += 1
        data["inventory_levels"] = inventory_levels

        # --------------------------------------------------------------------
        # 6. Purchase Orders
        # --------------------------------------------------------------------
        purchase_orders: list[dict[str, Any]] = []
        for poid in range(1, p.num_purchase_orders + 1):
            prod = products[(poid - 1) % len(products)]
            wh = warehouses[(poid - 1) % len(warehouses)]
            qty = self.catalog_rng.randint(50, 200)
            ucost = prod["unit_cost"]
            tcost = Decimal(qty) * ucost
            status = PurchaseOrderStatus.CLOSED if poid % 2 == 0 else PurchaseOrderStatus.PUT_AWAY
            created = self.catalog_rng.datetime_between(EPOCH_START, EPOCH_END)

            purchase_orders.append(
                {
                    "po_id": poid,
                    "po_number": f"PO-2025-{poid:06d}",
                    "supplier_name": f"Supplier Partner {(poid % 8) + 1} LLC",
                    "product_id": prod["product_id"],
                    "warehouse_id": wh["warehouse_id"],
                    "requested_quantity": qty,
                    "unit_cost": ucost,
                    "total_cost": tcost,
                    "status": status,
                    "created_at": created,
                    "updated_at": created,
                }
            )
        data["purchase_orders"] = purchase_orders

        # --------------------------------------------------------------------
        # 7. IT Services
        # --------------------------------------------------------------------
        num_services = min(p.num_it_services, len(STATIC_IT_SERVICES))
        it_services = [
            {
                "service_id": s["service_id"],
                "name": s["name"],
                "tier": s["tier"],
                "current_status": ServiceStatus.OPERATIONAL,
                "last_heartbeat": EPOCH_END,
            }
            for s in STATIC_IT_SERVICES[:num_services]
        ]
        data["it_services"] = it_services

        # --------------------------------------------------------------------
        # 8. Engineering Tasks
        # --------------------------------------------------------------------
        eng_employees = [
            e["employee_id"] for e in employees if e["department_id"] in ("ENG", "IT_OPS")
        ]
        if not eng_employees:
            eng_employees = [e["employee_id"] for e in employees]

        engineering_tasks: list[dict[str, Any]] = []
        for tid in range(1, p.num_tasks + 1):
            service = it_services[(tid - 1) % len(it_services)]
            assignee = eng_employees[(tid - 1) % len(eng_employees)]
            status = (
                EngineeringTaskStatus.DONE if tid % 3 == 0 else EngineeringTaskStatus.IN_PROGRESS
            )
            pr_url = (
                f"https://git.northstarcommerce.internal/pull/{tid:04d}"
                if status == EngineeringTaskStatus.DONE
                else None
            )

            engineering_tasks.append(
                {
                    "task_id": f"TASK-{tid:05d}",
                    "service_id": service["service_id"],
                    "title": f"Feature / Reliability Patch {tid:03d} for {service['service_id']}",
                    "assignee_id": assignee,
                    "status": status,
                    "pr_url": pr_url,
                    "created_at": EPOCH_START,
                    "updated_at": EPOCH_END,
                }
            )
        data["engineering_tasks"] = engineering_tasks

        # --------------------------------------------------------------------
        # 9. IT Incidents
        # --------------------------------------------------------------------
        it_incidents: list[dict[str, Any]] = []
        for inc_id in range(1, p.num_incidents + 1):
            service = it_services[(inc_id - 1) % len(it_services)]
            commander = eng_employees[(inc_id - 1) % len(eng_employees)]
            trig = self.itops_rng.datetime_between(
                EPOCH_START, EPOCH_END - datetime.timedelta(days=2)
            )
            mit = trig + datetime.timedelta(minutes=45)
            res = mit + datetime.timedelta(hours=2)

            it_incidents.append(
                {
                    "incident_id": inc_id,
                    "incident_number": f"INC-2025-{inc_id:06d}",
                    "service_id": service["service_id"],
                    "severity": (
                        IncidentSeverity.SEV2 if inc_id % 4 == 0 else IncidentSeverity.SEV3
                    ),
                    "status": IncidentStatus.POST_MORTEM_APPROVED,
                    "commander_id": commander,
                    "summary": f"Latency spike and degraded health on {service['service_id']}",
                    "mitigation_steps": "Automated pod failover and database connection pool expansion.",
                    "root_cause": "Transient downstream connection saturation.",
                    "triggered_at": trig,
                    "mitigated_at": mit,
                    "resolved_at": res,
                }
            )
        data["it_incidents"] = it_incidents

        # --------------------------------------------------------------------
        # 10. Customers & Addresses
        # --------------------------------------------------------------------
        customers: list[dict[str, Any]] = []
        customer_addresses: list[dict[str, Any]] = []
        addr_id = 1

        for cid in range(1, p.num_customers + 1):
            fname = self.cust_rng.choice(FIRST_NAMES)
            lname = self.cust_rng.choice(LAST_NAMES)
            email = f"{fname.lower()}.{lname.lower()}.{cid}@syntheticmail.internal"
            phone = f"+1-555-{self.cust_rng.randint(100, 999):03d}-{self.cust_rng.randint(1000, 9999):04d}"

            tier = (
                CustomerTier.PLATINUM
                if cid % 20 == 0
                else (CustomerTier.GOLD if cid % 5 == 0 else CustomerTier.STANDARD)
            )
            status = CustomerStatus.ACTIVE if cid % 25 != 0 else CustomerStatus.KYC_VERIFIED
            c_created = self.cust_rng.datetime_between(
                EPOCH_START, EPOCH_START + datetime.timedelta(days=30)
            )

            customers.append(
                {
                    "customer_id": cid,
                    "external_ref": f"CUST-{cid:06d}",
                    "first_name": fname,
                    "last_name": lname,
                    "email": email,
                    "phone": phone,
                    "tier": tier,
                    "status": status,
                    "created_at": c_created,
                    "updated_at": c_created,
                }
            )

            # Default Shipping Address
            city, state, zip_code = CITIES_STATES[(cid - 1) % len(CITIES_STATES)]
            street_num = 100 + (cid * 7) % 8900
            street_name = STREET_NAMES[(cid - 1) % len(STREET_NAMES)]
            customer_addresses.append(
                {
                    "address_id": addr_id,
                    "customer_id": cid,
                    "type": AddressType.SHIPPING,
                    "street1": f"{street_num} {street_name}",
                    "street2": None,
                    "city": city,
                    "state": state,
                    "postal_code": zip_code,
                    "country": "US",
                    "is_default": True,
                }
            )
            addr_id += 1

            # 60% have secondary Billing Address
            if cid % 5 != 0:
                customer_addresses.append(
                    {
                        "address_id": addr_id,
                        "customer_id": cid,
                        "type": AddressType.BILLING,
                        "street1": f"{street_num} {street_name} Suite B",
                        "street2": None,
                        "city": city,
                        "state": state,
                        "postal_code": zip_code,
                        "country": "US",
                        "is_default": False,
                    }
                )
                addr_id += 1

        data["customers"] = customers
        data["customer_addresses"] = customer_addresses

        # Map customer to primary address
        cust_to_shipping_addr = {
            ca["customer_id"]: ca["address_id"]
            for ca in customer_addresses
            if ca["type"] == AddressType.SHIPPING and ca["is_default"]
        }

        # --------------------------------------------------------------------
        # 11. Subscriptions
        # --------------------------------------------------------------------
        subscriptions: list[dict[str, Any]] = []
        plans = [
            (SubscriptionPlan.BASIC_MONTHLY, BillingInterval.MONTHLY, Decimal("9.99")),
            (SubscriptionPlan.PREMIUM_ANNUAL, BillingInterval.ANNUAL, Decimal("99.99")),
            (SubscriptionPlan.ENTERPRISE_VIP, BillingInterval.ANNUAL, Decimal("299.99")),
        ]
        for sub_id in range(1, p.num_subscriptions + 1):
            cid = ((sub_id - 1) % len(customers)) + 1
            plan_name, b_interval, u_price = plans[(sub_id - 1) % len(plans)]
            s_start = self.cust_rng.datetime_between(EPOCH_START, EPOCH_END)
            r_date = s_start + datetime.timedelta(
                days=365 if b_interval == BillingInterval.ANNUAL else 30
            )

            subscriptions.append(
                {
                    "subscription_id": sub_id,
                    "customer_id": cid,
                    "plan_name": plan_name,
                    "billing_interval": b_interval,
                    "unit_price": u_price,
                    "status": SubscriptionStatus.ACTIVE,
                    "start_date": s_start,
                    "renewal_date": r_date,
                    "cancelled_at": None,
                }
            )
        data["subscriptions"] = subscriptions

        # --------------------------------------------------------------------
        # 12. Orders, Order Items, Fulfillment Orders
        # --------------------------------------------------------------------
        orders: list[dict[str, Any]] = []
        order_items: list[dict[str, Any]] = []
        fulfillment_orders: list[dict[str, Any]] = []

        item_id_counter = 1
        ful_id_counter = 1

        # Integer cumulative weights for Zipfian customer & product choices
        cust_weights = [max(1, int(10_000_000 / ((i + 1) ** 1.2))) for i in range(len(customers))]
        prod_weights = [max(1, int(10_000_000 / ((j + 1) ** 1.1))) for j in range(len(products))]

        for oid in range(1, p.num_orders + 1):
            # Select customer via integer Zipfian distribution
            cid = self.order_rng.weighted_choice(range(1, len(customers) + 1), cust_weights)
            cust = customers[cid - 1]
            shipping_addr_id = cust_to_shipping_addr.get(cid, customer_addresses[0]["address_id"])

            num_items = 1 + ((oid * 7) % 4)  # 1 to 4 items
            order_subtotal = Decimal("0.00")

            for item_idx in range(num_items):
                item_pid = self.order_rng.weighted_choice(range(1, len(products) + 1), prod_weights)
                prod = products[item_pid - 1]
                qty = 1 if (oid + item_idx) % 5 != 0 else 2
                uprice = prod["retail_price"]
                ltotal = Decimal(qty) * uprice
                order_subtotal += ltotal

                order_items.append(
                    {
                        "order_item_id": item_id_counter,
                        "order_id": oid,
                        "product_id": item_pid,
                        "quantity": qty,
                        "unit_price": uprice,
                        "line_total": ltotal,
                    }
                )
                item_id_counter += 1

            # Order tax (8.25%) and discount calculations
            tax_cents = int(round(float(order_subtotal) * 0.0825 * 100))
            tax_amount = Decimal(f"{tax_cents // 100}.{tax_cents % 100:02d}")

            discount_amount = Decimal("0.00")
            if cust["tier"] in (CustomerTier.GOLD, CustomerTier.PLATINUM):
                disc_cents = int(round(float(order_subtotal) * 0.10 * 100))
                discount_amount = Decimal(f"{disc_cents // 100}.{disc_cents % 100:02d}")

            total_amount = order_subtotal + tax_amount - discount_amount
            if total_amount < Decimal("0.00"):
                total_amount = Decimal("0.00")

            # Deterministic lifecycle status
            if oid > p.num_invoices:
                # Orders without invoices/payments must not be in fulfilled/delivered/paid status (INV-ORD-001)
                if oid % 4 == 0:
                    ostatus = OrderStatus.CANCELLED
                elif oid % 3 == 0:
                    ostatus = OrderStatus.STOCK_RESERVED
                elif oid % 2 == 0:
                    ostatus = OrderStatus.PAYMENT_PENDING
                else:
                    ostatus = OrderStatus.CREATED
            else:
                if oid % 20 == 0:
                    ostatus = OrderStatus.REFUNDED
                elif oid % 15 == 0:
                    ostatus = OrderStatus.CANCELLED
                elif oid % 10 == 0:
                    ostatus = OrderStatus.FULFILLMENT_QUEUED
                elif oid % 7 == 0:
                    ostatus = OrderStatus.SHIPPED
                elif oid % 5 == 0:
                    ostatus = OrderStatus.PAID
                else:
                    ostatus = OrderStatus.DELIVERED

            o_created = self.order_rng.datetime_between(
                EPOCH_START + datetime.timedelta(days=10),
                EPOCH_END - datetime.timedelta(days=10),
            )

            orders.append(
                {
                    "order_id": oid,
                    "order_number": f"ORD-2025-{oid:06d}",
                    "customer_id": cid,
                    "shipping_address_id": shipping_addr_id,
                    "total_subtotal": order_subtotal,
                    "total_tax": tax_amount,
                    "total_discount": discount_amount,
                    "total_amount": total_amount,
                    "status": ostatus,
                    "created_at": o_created,
                    "updated_at": o_created,
                }
            )

            # Create fulfillment for eligible orders
            if ostatus in (
                OrderStatus.DELIVERED,
                OrderStatus.SHIPPED,
                OrderStatus.FULFILLMENT_QUEUED,
                OrderStatus.REFUNDED,
            ):
                wh = warehouses[(oid - 1) % len(warehouses)]
                f_status = (
                    FulfillmentStatus.DELIVERED
                    if ostatus in (OrderStatus.DELIVERED, OrderStatus.REFUNDED)
                    else (
                        FulfillmentStatus.IN_TRANSIT
                        if ostatus == OrderStatus.SHIPPED
                        else FulfillmentStatus.PENDING
                    )
                )
                disp = o_created + datetime.timedelta(days=1)
                deliv = (
                    disp + datetime.timedelta(days=2)
                    if f_status == FulfillmentStatus.DELIVERED
                    else None
                )

                fulfillment_orders.append(
                    {
                        "fulfillment_id": ful_id_counter,
                        "order_id": oid,
                        "warehouse_id": wh["warehouse_id"],
                        "tracking_number": f"TRK-NSC-{ful_id_counter:08d}",
                        "carrier": "FedEx" if oid % 2 == 0 else "UPS",
                        "status": f_status,
                        "dispatched_at": disp,
                        "delivered_at": deliv,
                        "created_at": o_created,
                    }
                )
                ful_id_counter += 1

        data["orders"] = orders
        data["order_items"] = order_items
        data["fulfillment_orders"] = fulfillment_orders

        # --------------------------------------------------------------------
        # 13. Invoices, Payments, Refunds
        # --------------------------------------------------------------------
        invoices: list[dict[str, Any]] = []
        payments: list[dict[str, Any]] = []
        refunds: list[dict[str, Any]] = []

        support_employees = [
            e["employee_id"] for e in employees if e["department_id"] in ("FIN", "SUPPORT")
        ]
        if not support_employees:
            support_employees = [e["employee_id"] for e in employees]

        num_inv = p.num_invoices
        pay_id_counter = 1
        ref_id_counter = 1

        for inv_id in range(1, num_inv + 1):
            order = orders[(inv_id - 1) % len(orders)]
            is_paid = order["status"] in (
                OrderStatus.PAID,
                OrderStatus.FULFILLMENT_QUEUED,
                OrderStatus.SHIPPED,
                OrderStatus.DELIVERED,
                OrderStatus.REFUNDED,
            )
            paid_amount = order["total_amount"] if is_paid else Decimal("0.00")

            inv_status = (
                InvoiceStatus.REFUNDED
                if order["status"] == OrderStatus.REFUNDED
                else (InvoiceStatus.PAID if is_paid else InvoiceStatus.ISSUED)
            )

            due_date = (order["created_at"] + datetime.timedelta(days=30)).date()

            invoices.append(
                {
                    "invoice_id": inv_id,
                    "invoice_number": f"INV-2025-{inv_id:06d}",
                    "order_id": order["order_id"],
                    "customer_id": order["customer_id"],
                    "subtotal": order["total_subtotal"],
                    "tax_amount": order["total_tax"],
                    "total_amount": order["total_amount"],
                    "paid_amount": paid_amount,
                    "status": inv_status,
                    "due_date": due_date,
                    "created_at": order["created_at"],
                }
            )

            # Create payment if paid
            if paid_amount > Decimal("0.00"):
                pid = pay_id_counter
                pay_id_counter += 1
                p_status = (
                    PaymentStatus.REFUNDED
                    if order["status"] == OrderStatus.REFUNDED
                    else PaymentStatus.SETTLED
                )

                payments.append(
                    {
                        "payment_id": pid,
                        "payment_ref": f"PAY-2025-{pid:06d}",
                        "invoice_id": inv_id,
                        "customer_id": order["customer_id"],
                        "amount": paid_amount,
                        "payment_method": PaymentMethod.CREDIT_CARD
                        if inv_id % 3 != 0
                        else PaymentMethod.ACH,
                        "status": p_status,
                        "idempotency_key": f"IDEMP-PAY-{pid:06d}-{self.order_rng.alphanumeric(8)}",
                        "created_at": order["created_at"] + datetime.timedelta(hours=1),
                    }
                )

                # Create refund if order is refunded
                if order["status"] == OrderStatus.REFUNDED:
                    rid = ref_id_counter
                    ref_id_counter += 1
                    approver = support_employees[(rid - 1) % len(support_employees)]

                    refunds.append(
                        {
                            "refund_id": rid,
                            "refund_ref": f"REF-2025-{rid:06d}",
                            "payment_id": pid,
                            "order_id": order["order_id"],
                            "amount": paid_amount,
                            "reason": "Customer Return - Standard Inspection Passed",
                            "approved_by": approver,
                            "status": RefundStatus.SETTLED,
                            "created_at": order["created_at"] + datetime.timedelta(days=4),
                        }
                    )

        # Ensure at least 1 refund for profiles expecting refunds (e.g. minimal or test)
        if not refunds and payments:
            pay = payments[0]
            ord_for_pay = next(
                o for o in orders if o["order_id"] == invoices[pay["invoice_id"] - 1]["order_id"]
            )
            approver = support_employees[0]
            refunds.append(
                {
                    "refund_id": 1,
                    "refund_ref": "REF-2025-000001",
                    "payment_id": pay["payment_id"],
                    "order_id": ord_for_pay["order_id"],
                    "amount": pay["amount"],
                    "reason": "Customer Satisfaction Adjustment",
                    "approved_by": approver,
                    "status": RefundStatus.SETTLED,
                    "created_at": pay["created_at"] + datetime.timedelta(days=3),
                }
            )

        data["invoices"] = invoices
        data["payments"] = payments
        data["refunds"] = refunds

        # --------------------------------------------------------------------
        # 14. Chart of Accounts & Double-Entry Ledger Entries (INV-05)
        # --------------------------------------------------------------------
        ledger_accounts = [dict(acct) for acct in STATIC_LEDGER_ACCOUNTS]
        ledger_entries: list[dict[str, Any]] = []
        entry_id_counter = 1

        # 1. Invoices: Debit 1200-AR, Credit 2020-TAX-PAYABLE, Credit 4010-SALES-REVENUE
        for inv in invoices:
            total_amt = inv["total_amount"]
            tax_amt = inv["tax_amount"]
            net_rev = total_amt - tax_amt  # Exact balance conservation

            if total_amt > Decimal("0.00"):
                tx_ref = f"TX-INV-{inv['invoice_id']:06d}"
                # Debit AR
                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "1200-AR",
                        "entry_type": LedgerEntryType.DEBIT,
                        "amount": total_amt,
                        "description": f"Invoice {inv['invoice_number']} billing",
                        "posted_at": inv["created_at"],
                    }
                )
                entry_id_counter += 1

                # Credit Tax Payable (if any)
                if tax_amt > Decimal("0.00"):
                    ledger_entries.append(
                        {
                            "entry_id": entry_id_counter,
                            "transaction_ref": tx_ref,
                            "account_id": "2020-TAX-PAYABLE",
                            "entry_type": LedgerEntryType.CREDIT,
                            "amount": tax_amt,
                            "description": f"Invoice {inv['invoice_number']} sales tax",
                            "posted_at": inv["created_at"],
                        }
                    )
                    entry_id_counter += 1

                # Credit Sales Revenue
                if net_rev > Decimal("0.00"):
                    ledger_entries.append(
                        {
                            "entry_id": entry_id_counter,
                            "transaction_ref": tx_ref,
                            "account_id": "4010-SALES-REVENUE",
                            "entry_type": LedgerEntryType.CREDIT,
                            "amount": net_rev,
                            "description": f"Invoice {inv['invoice_number']} gross revenue",
                            "posted_at": inv["created_at"],
                        }
                    )
                    entry_id_counter += 1

        # 2. Payments: Debit 1010-CASH, Credit 1200-AR
        for pay in payments:
            if pay["amount"] > Decimal("0.00"):
                tx_ref = f"TX-PAY-{pay['payment_id']:06d}"
                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "1010-CASH",
                        "entry_type": LedgerEntryType.DEBIT,
                        "amount": pay["amount"],
                        "description": f"Payment {pay['payment_ref']} settlement",
                        "posted_at": pay["created_at"],
                    }
                )
                entry_id_counter += 1

                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "1200-AR",
                        "entry_type": LedgerEntryType.CREDIT,
                        "amount": pay["amount"],
                        "description": f"Payment {pay['payment_ref']} clearance",
                        "posted_at": pay["created_at"],
                    }
                )
                entry_id_counter += 1

        # 3. Refunds: Debit 5030-REFUNDS-ALLOWANCE, Credit 1010-CASH
        for ref in refunds:
            if ref["amount"] > Decimal("0.00"):
                tx_ref = f"TX-REF-{ref['refund_id']:06d}"
                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "5030-REFUNDS-ALLOWANCE",
                        "entry_type": LedgerEntryType.DEBIT,
                        "amount": ref["amount"],
                        "description": f"Refund {ref['refund_ref']} return allowance",
                        "posted_at": ref["created_at"],
                    }
                )
                entry_id_counter += 1

                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "1010-CASH",
                        "entry_type": LedgerEntryType.CREDIT,
                        "amount": ref["amount"],
                        "description": f"Refund {ref['refund_ref']} cash payout",
                        "posted_at": ref["created_at"],
                    }
                )
                entry_id_counter += 1

        # 4. Purchase Orders: Debit 1400-INVENTORY, Credit 2010-AP
        for po in purchase_orders:
            if po["status"] in (PurchaseOrderStatus.CLOSED, PurchaseOrderStatus.PUT_AWAY) and po[
                "total_cost"
            ] > Decimal("0.00"):
                tx_ref = f"TX-PO-{po['po_id']:06d}"
                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "1400-INVENTORY",
                        "entry_type": LedgerEntryType.DEBIT,
                        "amount": po["total_cost"],
                        "description": f"PO {po['po_number']} inbound inventory",
                        "posted_at": po["created_at"],
                    }
                )
                entry_id_counter += 1

                ledger_entries.append(
                    {
                        "entry_id": entry_id_counter,
                        "transaction_ref": tx_ref,
                        "account_id": "2010-AP",
                        "entry_type": LedgerEntryType.CREDIT,
                        "amount": po["total_cost"],
                        "description": f"PO {po['po_number']} supplier payable",
                        "posted_at": po["created_at"],
                    }
                )
                entry_id_counter += 1

        # Recalculate account balances
        acct_debits: dict[str, Decimal] = {
            a["account_id"]: Decimal("0.00") for a in ledger_accounts
        }
        acct_credits: dict[str, Decimal] = {
            a["account_id"]: Decimal("0.00") for a in ledger_accounts
        }
        for le in ledger_entries:
            aid = le["account_id"]
            if le["entry_type"] == LedgerEntryType.DEBIT:
                acct_debits[aid] += le["amount"]
            else:
                acct_credits[aid] += le["amount"]

        for a in ledger_accounts:
            aid = a["account_id"]
            atype = a["account_type"]
            if atype in (LedgerAccountType.ASSET, LedgerAccountType.EXPENSE):
                a["balance"] = acct_debits[aid] - acct_credits[aid]
            else:
                a["balance"] = acct_credits[aid] - acct_debits[aid]

        data["ledger_accounts"] = ledger_accounts
        data["ledger_entries"] = ledger_entries

        # --------------------------------------------------------------------
        # 15. Support Tickets & Ticket Comments
        # --------------------------------------------------------------------
        support_tickets: list[dict[str, Any]] = []
        ticket_comments: list[dict[str, Any]] = []
        comment_id_counter = 1

        support_staff = [e["employee_id"] for e in employees if e["department_id"] == "SUPPORT"]
        if not support_staff:
            support_staff = [e["employee_id"] for e in employees]

        categories = [
            TicketCategory.SHIPPING,
            TicketCategory.BILLING,
            TicketCategory.RETURN_REFUND,
            TicketCategory.PRODUCT_DEFECT,
            TicketCategory.ACCOUNT,
            TicketCategory.OTHER,
        ]

        for tid in range(1, p.num_tickets + 1):
            cid = ((tid - 1) % len(customers)) + 1
            ord_id = ((tid - 1) % len(orders)) + 1 if tid % 2 == 0 else None
            assignee = support_staff[(tid - 1) % len(support_staff)]
            cat = categories[(tid - 1) % len(categories)]
            t_created = self.support_rng.datetime_between(EPOCH_START, EPOCH_END)
            t_resolved = t_created + datetime.timedelta(hours=6)

            support_tickets.append(
                {
                    "ticket_id": tid,
                    "ticket_number": f"TICK-2025-{tid:06d}",
                    "customer_id": cid,
                    "order_id": ord_id,
                    "category": cat,
                    "priority": TicketPriority.MEDIUM if tid % 3 == 0 else TicketPriority.LOW,
                    "status": TicketStatus.CLOSED if tid % 4 == 0 else TicketStatus.OPEN,
                    "assignee_id": assignee,
                    "subject": f"Inquiry regarding {cat.value.lower().replace('_', ' ')} for reference {tid:04d}",
                    "created_at": t_created,
                    "updated_at": t_resolved,
                    "resolved_at": t_resolved if tid % 4 == 0 else None,
                }
            )

            # Comment 1: Customer initial query
            ticket_comments.append(
                {
                    "comment_id": comment_id_counter,
                    "ticket_id": tid,
                    "author_type": CommentAuthorType.CUSTOMER,
                    "author_id": cid,
                    "body": "Hello, I would like to inquire about the status of my order and tracking information.",
                    "created_at": t_created,
                }
            )
            comment_id_counter += 1

            # Comment 2: Support Agent response
            ticket_comments.append(
                {
                    "comment_id": comment_id_counter,
                    "ticket_id": tid,
                    "author_type": CommentAuthorType.AGENT,
                    "author_id": assignee,
                    "body": "Thank you for reaching out. We have reviewed your account and updated the details.",
                    "created_at": t_created + datetime.timedelta(minutes=30),
                }
            )
            comment_id_counter += 1

        data["support_tickets"] = support_tickets
        data["ticket_comments"] = ticket_comments

        return data

    async def generate_all(self, session: AsyncSession) -> dict[str, int]:
        """
        Execute full database generation into an active AsyncSession.
        Topologically inserts all 22 domain tables, updates department heads,
        recalculates ledger account balances, and synchronizes all serial sequences.
        """
        data = self.synthesize_dataset()
        counts: dict[str, int] = {}

        # --------------------------------------------------------------------
        # : Zero-Dependency Master / Catalog (Tier 0)
        # --------------------------------------------------------------------
        counts["departments"] = await bulk_insert_chunked(session, Department, data["departments"])
        counts["customers"] = await bulk_insert_chunked(session, Customer, data["customers"])
        counts["warehouses"] = await bulk_insert_chunked(session, Warehouse, data["warehouses"])
        counts["products"] = await bulk_insert_chunked(session, Product, data["products"])
        counts["ledger_accounts"] = await bulk_insert_chunked(
            session, LedgerAccount, data["ledger_accounts"]
        )
        counts["it_services"] = await bulk_insert_chunked(session, ITService, data["it_services"])

        # --------------------------------------------------------------------
        # : Direct Dependents of Root (Tier 1)
        # --------------------------------------------------------------------
        counts["employees"] = await bulk_insert_chunked(session, Employee, data["employees"])
        counts["subscriptions"] = await bulk_insert_chunked(
            session, Subscription, data["subscriptions"]
        )
        counts["customer_addresses"] = await bulk_insert_chunked(
            session, CustomerAddress, data["customer_addresses"]
        )
        counts["inventory_levels"] = await bulk_insert_chunked(
            session, InventoryLevel, data["inventory_levels"]
        )
        counts["purchase_orders"] = await bulk_insert_chunked(
            session, PurchaseOrder, data["purchase_orders"]
        )
        counts["ledger_entries"] = await bulk_insert_chunked(
            session, LedgerEntry, data["ledger_entries"]
        )

        # --------------------------------------------------------------------
        # : Dependents of Level 0 & 1 (Tier 2)
        # --------------------------------------------------------------------
        counts["engineering_tasks"] = await bulk_insert_chunked(
            session, EngineeringTask, data["engineering_tasks"]
        )
        counts["it_incidents"] = await bulk_insert_chunked(
            session, ITIncident, data["it_incidents"]
        )
        counts["orders"] = await bulk_insert_chunked(session, Order, data["orders"])

        # --------------------------------------------------------------------
        # : Dependents of Orders (Tier 3)
        # --------------------------------------------------------------------
        counts["fulfillment_orders"] = await bulk_insert_chunked(
            session, FulfillmentOrder, data["fulfillment_orders"]
        )
        counts["invoices"] = await bulk_insert_chunked(session, Invoice, data["invoices"])
        counts["support_tickets"] = await bulk_insert_chunked(
            session, SupportTicket, data["support_tickets"]
        )
        counts["order_items"] = await bulk_insert_chunked(session, OrderItem, data["order_items"])

        # --------------------------------------------------------------------
        # : Dependents of Invoices & Tickets (Tier 4 & 5)
        # --------------------------------------------------------------------
        counts["payments"] = await bulk_insert_chunked(session, Payment, data["payments"])
        counts["ticket_comments"] = await bulk_insert_chunked(
            session, TicketComment, data["ticket_comments"]
        )
        counts["refunds"] = await bulk_insert_chunked(session, Refund, data["refunds"])

        # --------------------------------------------------------------------
        # : Post-Insertion Hook 1 - Department Heads Link
        # --------------------------------------------------------------------
        # For each department, set head_of_department_id to employee #1 of that dept
        for emp in data["employees"]:
            if emp["manager_id"] is None:
                await session.execute(
                    update(Department)
                    .where(Department.department_id == emp["department_id"])
                    .values(head_of_department_id=emp["employee_id"])
                )

        # --------------------------------------------------------------------
        # : Post-Insertion Hook 2 - Ledger Account Balances
        # --------------------------------------------------------------------
        for acct in data["ledger_accounts"]:
            await session.execute(
                update(LedgerAccount)
                .where(LedgerAccount.account_id == acct["account_id"])
                .values(balance=acct["balance"])
            )

        # --------------------------------------------------------------------
        # : Sequence Synchronization (setval for all serial PKs)
        # --------------------------------------------------------------------
        await self.sync_all_sequences(session)

        return counts

    async def sync_all_sequences(self, session: AsyncSession) -> None:
        """Synchronize PostgreSQL internal sequence counters with maximum primary key values."""
        for table, pk in TABLES_WITH_SERIAL_PKS:
            query = text(f"""
                SELECT setval(
                    pg_get_serial_sequence('{table}', '{pk}'),
                    COALESCE((SELECT max({pk}) FROM {table}), 1)
                )
            """)
            await session.execute(query)

    async def populate_database(
        self,
        db_url: str | None = None,
        drop_existing: bool = True,
        validate: bool = True,
    ) -> dict[str, int]:
        """
        High-level orchestration entrypoint:
        1. Initialize / drop schema
        2. Generate and bulk-insert data within a single managed transaction
        3. Run validation suite
        4. Return record counts dictionary
        """
        target_db_url = db_url or settings.database_url
        engine = get_engine(target_db_url)

        if drop_existing:
            await init_db(drop_existing=True, engine=engine)

        session_factory = get_session_factory(engine)
        async with session_factory() as session, session.begin():
            counts = await self.generate_all(session)

        if validate:
            async with session_factory() as val_session:
                validator = CompanyValidator(val_session)
                await validator.validate_all(profile=self.profile, raise_on_failure=True)

        await engine.dispose()
        return counts
