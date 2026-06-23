from dotenv import load_dotenv
load_dotenv()
from pydantic import BaseModel, field_validator, model_validator
from typing import Optional
import re


class LineItem(BaseModel):
    description:  Optional[str]   = None
    quantity:     Optional[float] = None
    unit_price:   Optional[float] = None
    total:        Optional[float] = None

class Invoice(BaseModel):
    vendor_name:          Optional[str]   = None
    invoice_number:       Optional[str]   = None
    date:                 Optional[str]   = None
    cashier:              Optional[str]   = None
    line_items:           list[LineItem]  = []
    subtotal:             Optional[float] = None
    rounding_adjustment:  Optional[float] = 0.0
    grand_total:          Optional[float] = None
    cash_given:           Optional[float] = None
    change:               Optional[float] = None
    currency:             Optional[str]   = None
    confidence_flags:     list[str]       = []  # warnings go here

    @field_validator("date")
    @classmethod
    def validate_date(cls, v):
        if v and not re.match(r"\d{2}/\d{2}/\d{4}", v):
            raise ValueError(f"Date format should be DD/MM/YYYY, got: {v}")
        return v

    @model_validator(mode="after")
    def check_totals(self):
        # Check line items sum matches subtotal
        if self.line_items and self.subtotal:
            computed = sum(
                item.total for item in self.line_items
                if item.total is not None
            )
            if abs(computed - self.subtotal) > 1.0:
                self.confidence_flags.append(
                    f"Line items sum ({computed:.2f}) "
                    f"doesn't match subtotal ({self.subtotal:.2f})"
                )

        # Check cash - grand_total = change
        if all(v is not None for v in
               [self.cash_given, self.grand_total, self.change]):
            expected_change = round(self.cash_given - self.grand_total, 2)
            if abs(expected_change - self.change) > 0.05:
                self.confidence_flags.append(
                    f"Change mismatch: expected {expected_change}, "
                    f"got {self.change}"
                )
        return self


def validate_invoice(raw_dict: dict) -> Invoice:
    invoice = Invoice(**raw_dict)
    if invoice.confidence_flags:
        print("⚠ Validation warnings:")
        for flag in invoice.confidence_flags:
            print(f"   - {flag}")
    else:
        print("✓ Invoice passed all validation checks")
    return invoice


if __name__ == "__main__":
    import json

    with open("extracted_invoice.json") as f:
        raw = json.load(f)

    invoice = validate_invoice(raw)
    print("\nFinal validated invoice:")
    print(invoice.model_dump_json(indent=2))