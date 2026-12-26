# Task 1: Exploratory Data Analysis (EDA) on Retail Sales Data

## Overview
Exploratory Data Analysis on a 9,800-row retail sales dataset (2015–2018) using Python (`pandas`, `matplotlib`, `seaborn`) as part of the Oasis Infobyte Data Analytics Internship.

## Dataset Summary
- **Records & Columns:** 9,800 rows across 18 columns (`Order Date`, `Ship Date`, `Ship Mode`, `Segment`, `Country`, `City`, `State`, `Postal Code`, `Region`, `Category`, `Sub-Category`, `Product Name`, `Sales`, etc.).
- **Data Preparation:** Converted `Order Date` to `datetime`, derived `Order_Month` and `Order_Quarter`, checked missing values (`Postal Code` has 11 missing values and is treated as an identifier rather than a numeric metric), and noted that customer demographics in this dataset are represented via `Segment` and geography rather than age or gender.

## Key Observations
- **Sales Distribution:** Order values are strongly right-skewed—most orders are modest, while high-ticket purchases push the average and maximum well above the median.
- **Time Trends:** Sales grow across the multi-year window with noticeable seasonal variations and stronger late-year / Q4 activity.
- **Customer Segments & Geography:** Revenue and order volume vary across `Consumer`, `Corporate`, and `Home Office` segments, as well as across regions and top states.
- **Category & Product Leaders:** **Technology** generates the highest total category revenue, and the **Canon imageCLASS 2200 Advanced Copier** ranks first among top-selling products.

## Actionable Recommendations
1. **Stock High-Demand & High-Ticket Items Before Peak Periods:** Keep strong inventory coverage for top-performing Technology products (such as copiers, printers, and binding/office equipment) ahead of peak quarters so stockouts do not delay high-value orders.
2. **Focus Retention & Campaigns on Top Segments and Regions:** Tailor repeat-order offers and targeted promotions toward high-contributing customer segments and top-performing states/regions while auditing softer areas for growth opportunities.
3. **Maintain Clean Order & Location Identifiers:** Keep date fields parsed as `datetime`, treat `Postal Code` as a text/ID field rather than a number, and resolve missing postal codes to improve regional reporting and fulfillment accuracy.

## How to Run
1. Open the project folder in VS Code or Jupyter Notebook.
2. Ensure `pandas`, `matplotlib`, and `seaborn` are installed.
3. Run all cells in the notebook to reproduce the summary statistics and charts.
