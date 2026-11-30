import matplotlib.pyplot as plt
from collections import Counter

with open("missing_cwa_hour.txt", "r") as f:
    lines = f.read().splitlines()

years = []
months = []

for line in lines:
    # line: 2025-05-21_00
    date_part = line.split("_")[0]   # 2025-05-21
    year, month, day = date_part.split("-")
    
    years.append(int(year))
    months.append(int(month))

year_count = Counter(years)
month_count = Counter(months)

years_sorted = sorted(year_count.keys())
counts_sorted = [year_count[y] for y in years_sorted]
TOTAL_HOURS_PER_YEAR = 365 * 24


plt.figure()
plt.bar(years_sorted, counts_sorted)
plt.xlabel("Year")
plt.ylabel("# Missing Hours")
plt.title("Missing CWA Hours per Year")


# 在每個 bar 上加比例文字
for year, count in zip(years_sorted, counts_sorted):
    ratio = count * 100 / TOTAL_HOURS_PER_YEAR
    plt.text(year, count, f"{ratio:.2f} %", ha='center', va='bottom')


plt.tight_layout()
plt.savefig("missing_hours_per_year.png", dpi=300)  
plt.close()   

plt.figure()
plt.bar(month_count.keys(), month_count.values())
plt.xlabel("Month")
plt.ylabel("# Missing Hours")
plt.title("Missing CWA Hours per Month")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig("missing_hours_per_month.png", dpi=300) 
plt.close()

month_days = {
    1: 31, 2: 28, 3: 31, 4: 30,
    5: 31, 6: 30, 7: 31, 8: 31,
    9: 30, 10: 31, 11: 30, 12: 31
}

for y in years_sorted:
    
    # 取出該年的月份資料
    months_in_year = [
        m for yr, m in zip(years, months) if yr == y
    ]
    
    month_count_year = Counter(months_in_year)
    
    months_sorted = list(range(1, 13))
    counts_sorted = [month_count_year.get(m, 0) for m in months_sorted]
    
    plt.figure()
    plt.bar(months_sorted, counts_sorted)
    plt.xlabel("Month")
    plt.ylabel("# Missing Hours")
    plt.title(f"Missing CWA Hours per Month in {y}")
    plt.xticks(range(1, 13))
    
    # 加上比例標籤
    for m, count in zip(months_sorted, counts_sorted):
        total_hours = month_days[m] * 24
        ratio = count * 100 / total_hours
        
        plt.text(
            m,
            count,
            f"{ratio:.2f} %",
            ha='center',
            va='bottom'
        )
    
    plt.tight_layout()
    plt.savefig(f"nohup_{y}_missing_per_month.png", dpi=300)
    plt.close()