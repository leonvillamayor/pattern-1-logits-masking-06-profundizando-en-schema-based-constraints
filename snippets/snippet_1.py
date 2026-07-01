from pydantic import BaseModel, Field

class PaymentLetter(BaseModel):
    invoice_id: str = Field(pattern=r"^INV-\d{6}$")
    customer_name: str
    amount_due: float = Field(gt=0)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    related_invoice: str | None = Field(default=None, pattern=r"^INV-\d{6}$")