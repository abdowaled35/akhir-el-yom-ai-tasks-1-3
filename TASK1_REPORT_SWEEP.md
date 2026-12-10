# Task 1 report sweep — completed

The current English deliverable is `reports/Task_1_Pricing_Engine_Case_Study.pdf`.

- [x] Searched report source, code excerpts, notebook text, captions and exported PDF text for the retired pricing exception identifier. The current report uses `PricingBoundsNotApplicable` for infeasible merchant bounds.
- [x] Replaced the pre-A1 adaptive example with a current quote that caps the published price at the backend-supplied `last_published_price` and recomputes the discount.
- [x] Stated that zero remaining hours means expired with `current_price = null`, even though the linear formula gives 50 EGP in the worked example.
- [x] Stated that `last_published_price = null` means verified first pricing and offers no previous-price cap; a concurrent publication conflict belongs to the backend transaction.
- [x] Exported the current three-page PDF, rendered all three pages, and inspected the chart, table, captions and worked examples visually.

Older PDFs under `output/pdf/` are outside the current deliverable set documented in `reports/README.md`.
