from typing import Any, Dict, List, Optional


class FedexAPIError(Exception):
  """A FedEx 4xx refusal, carried through to our caller as the same status.

  Deliberately not a ValueError: the router maps ValueError to a 400 VALIDATION_ERROR.
  str() holds only the status and FedEx error codes, never the response text.
  """

  def __init__(self, status_code: int, errors: Optional[List[Dict[str, Any]]] = None):
    self.status_code = status_code
    self.errors = errors or []
    self.error_codes = [str(e.get("code")) for e in self.errors if isinstance(e, dict) and e.get("code")]
    self.message = f"FedEx refused the request with status {status_code}"
    if self.error_codes:
      self.message += f" ({', '.join(self.error_codes)})"
    super().__init__(self.message)
