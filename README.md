# BuiltX street scanner

Reads public street-level photos (Mapillary, CC BY-SA 4.0) for JazzCash, Easypaisa and Raast
payment boards on shopfronts, and sends only the matches (photo id, position, provider) to the
BuiltX AI Retail Intelligence app. Runs on GitHub Actions; the app hands out areas and the
Mapillary token at run time, authenticated with the `BRI_SCANNER_KEY` repository secret.
No keys or app code live in this repository.

Copyright © 2026 BuiltX AI Pvt Ltd. All rights reserved.
