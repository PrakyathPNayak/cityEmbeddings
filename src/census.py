"""Words that stand for a high / low value of each US Census attribute."""
ACS_ANCHORS = {"age_under18": ("children families", ""), "age_18_24": ("college students university", ""), "age_25_34": ("young professionals nightlife", ""),
     "age_65up": ("retirees elderly retirement", ""), "age_median": ("retirees elderly", "youthful students"), "cul_black": ("african american soul", ""), "cul_hispanic": ("hispanic latino", ""),
     "cul_asian": ("asian immigrants", ""), "cul_diversity": ("diverse multicultural", "homogeneous"), "cul_foreign_born": ("immigrants multicultural", ""),
     "tra_car": ("driving suburban freeways", "walkable"), "tra_transit": ("subway transit trains", ""), "tra_bike": ("bicycles cycling", ""), "tra_walk": ("pedestrian walkable", ""),
     "tra_wfh": ("software telecommuting", ""), "tra_minutes": ("traffic congestion commuters", ""), "eco_income": ("wealthy affluent", "poverty"),
     "eco_home": ("expensive luxury", "cheap affordable"), "eco_degree": ("educated university", "industrial factories")}
