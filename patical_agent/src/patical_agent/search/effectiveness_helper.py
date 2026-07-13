# -*- coding: utf-8 -*-
# 通联数据机密
# --------------------------------------------------------------------
# 通联数据股份公司版权所有 © 2013-2023
#
# 注意：本文所载所有信息均属于通联数据股份公司资产。本文所包含的知识和技术概念均属于
# 通联数据产权，并可能由中国、美国和其他国家专利或申请中的专利所覆盖，并受商业秘密或
# 版权法保护。
# 除非事先获得通联数据股份公司书面许可，严禁传播文中信息或复制本材料。
#
# DataYes CONFIDENTIAL
# --------------------------------------------------------------------
# Copyright © 2013-2023 DataYes, All Rights Reserved.
#
# NOTICE: All information contained herein is the property of DataYes
# Incorporated. The intellectual and technical concepts contained herein are
# proprietary to DataYes Incorporated, and may be covered by China, U.S. and
# Other Countries Patents, patents in process, and are protected by trade
# secret or copyright law.
# Dissemination of this information or reproduction of this material is
# strictly forbidden unless prior written permission is obtained from DataYes.

import re
from datetime import datetime, timedelta

'''
时效性
x年-y年	x年1月1日——y年12月31日	y≤T
x年	x年1月1日——至今	x≤T
x年x月	x年x月1日——至今	x≤T
去年	T-1年1月1日——至今
近年	T-3年1月1日——至今	
历年	T-10年1月1日——至今	
近x年	T-x年1月1日——至今	x≤T
今年	T年1月1日——至今	
上半年	T年1月1日——至今	
一季度/Q1	T年1月1日——至今	
二季度/Q2	T年4月1日——至今	
下半年	T年7月1日——至今	
三季度/Q3	T年7月1日——至今	
四季度/Q4	T年10月1日——至今
年报	T年年报	

近x月	T-x月1日——至今	x≤T
上个月	T年T-1月1日——至今	
本月/这个月	T年T月1日——至今	
x月-y月	T年x月1日——T年y月31日	y≤T
x月	T年x月1日——至今	x≤T
x月x日	T年x月x日——至今	x≤T

近一周	T-7日——T日	
上周	T-7日——T日
本周	T-7日——T日

昨天/昨日	T-1日	
x日	T年T月x日——至今	x≤T
今天/本日/今日	T日	

'''


class EffectivenessHelper(object):
    def __init__(self) -> None:
        # 注意规则之间存在包含关系 按照优先级顺序排序

        # 年
        self.EXPR_YEAR_YEAR = r'(\d{2,4})年.+(\d{2,4})年'
        self.EXPR_YEAR_MONTH = r'(\d{2,4})年(\d{1,2})月'
        self.EXPR_H1_YEAR = r'(\d{2,4})?年?上半年'
        self.EXPR_H2_YEAR = r'(\d{2,4})?年?下半年'
        # 第? 用于兼容 "第一季度" 和 "一季度" 两种写法；
        # 不加 第? 会导致 "2024年第一季度" 中的年份被跳过（"第" 阻断了 年? 和季度词的连接）
        self.EXPR_Q1_YEAR = r'(\d{2,4})?年?第?(一季度|1季度|Q1|一季报|1季报)'
        self.EXPR_Q2_YEAR = r'(\d{2,4})?年?第?(二季度|2季度|Q2|二季报|2季报)'
        self.EXPR_Q3_YEAR = r'(\d{2,4})?年?第?(三季度|3季度|Q3|三季报|3季报)'
        self.EXPR_Q4_YEAR = r'(\d{2,4})?年?第?(四季度|4季度|Q4|四季报|4季报)'
        self.EXPR_RECENTS_YEAR = r'近(\d{1,2})年'
        self.EXPR_YEAR = r'(\d{2,4})年'
        self.EXPR_LAST_YEAR = r'去年'
        self.EXPR_RECENT_YEAR = r'近年'
        self.EXPR_OVER_YEAR = r'历年'
        self.EXPR_THIS_YEAR = r'今年'
        self.EXPR_YEAR_REPORT = r'(年报|半年报)'
        self.EXPR_HISTORY = r'历史|历史上'
        
        # 月
        self.EXPR_MONTH_MONTH = r'(\d{1,2})月.+(\d{1,2})月'
        self.EXPR_MONTH_DAY = r'(\d{1,2})月(\d{1,2})日'
        self.EXPR_RECENTS_MONTH = r'近(\d{1,2})月'
        self.EXPR_MONTH = r'(\d{1,2})月'
        self.EXPR_LAST_MONTH = r'(上个月|上月)'
        self.EXPR_THIS_MONTH = r'(本月|这个月|当月)'

        # 周
        self.EXPR_LAST_WEEK = r'(上周|上一周)'
        self.EXPR_THIS_WEEK = r'(过去一周|近一周|本周|这周)'

        # 日
        self.EXPR_LAST_DAY = r'(昨天|昨夜|昨晚|后半夜|半夜)'
        self.EXPR_LAST2_DAY = r'前天'
        self.EXPR_DAY = r'(\d{1,2})日'
        self.EXPR_THIS_DAY = r'(今天|本日|今日)'

        #最新,最近
        self.EXPR_LATEST = r'(最新|最近|近期|近日|这几天)'


    def getTimeByRule(self, query):
        try:
            # 年
            if re.search(self.EXPR_YEAR_YEAR, query):
                # print("EXPR_YEAR_YEAR")
                # x年1月1日——y年12月31日
                match = re.search(self.EXPR_YEAR_YEAR, query)
                y1 = int(match.group(1))
                y1 = y1 if y1 > 2000 else 2000 + y1
                t1 = datetime(y1, 1, 1, 0, 0, 0)
                y2 = int(match.group(2))
                y2 = y2 if y2 > 2000 else 2000 + y2
                t2 = datetime(y2, 12, 31, 23, 59, 59)
            elif re.search(self.EXPR_YEAR_MONTH, query):
                # print("EXPR_YEAR_MONTH")
                # x年x月1日——至今
                match = re.search(self.EXPR_YEAR_MONTH, query)
                y1 = int(match.group(1))
                m1 = int(match.group(2))
                y1 = y1 if y1 > 2000 else 2000 + y1
                t1 = datetime(y1, m1, 1, 0, 0, 0)
                t2 = datetime.now()
            elif re.search(self.EXPR_H1_YEAR, query):
                # print("EXPR_H1_YEAR")
                # T年1月1日——至今
                match = re.search(self.EXPR_H1_YEAR, query)
                if match.group(1):
                    y1 = int(match.group(1))
                    y1 = y1 if y1 > 2000 else 2000 + y1
                    t1 = datetime(y1, 1, 1, 0, 0, 0)
                    t2 = datetime.now()
                else:
                    t2 = datetime.now()
                    t1 = datetime(t2.year, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_H2_YEAR, query):
                # print("EXPR_H2_YEAR")
                # T年7月1日——至今
                match = re.search(self.EXPR_H2_YEAR, query)
                if match.group(1):
                    y1 = int(match.group(1))
                    y1 = y1 if y1 > 2000 else 2000 + y1
                    t1 = datetime(y1, 7, 1, 0, 0, 0)
                    t2 = datetime.now()
                else:
                    t2 = datetime.now()
                    t1 = datetime(t2.year, 7, 1, 0, 0, 0)
            elif re.search(self.EXPR_Q1_YEAR, query):
                # print("EXPR_Q1_YEAR")
                # T年1月1日——至今	
                match = re.search(self.EXPR_Q1_YEAR, query)
                if match.group(1):
                    y1 = int(match.group(1))
                    y1 = y1 if y1 > 2000 else 2000 + y1
                    t1 = datetime(y1, 1, 1, 0, 0, 0)
                    t2 = datetime.now()
                else:
                    t2 = datetime.now()
                    t1 = datetime(t2.year, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_Q2_YEAR, query):
                # print("EXPR_Q2_YEAR")
                # T年4月1日——至今	
                match = re.search(self.EXPR_Q2_YEAR, query)
                if match.group(1):
                    y1 = int(match.group(1))
                    y1 = y1 if y1 > 2000 else 2000 + y1
                    t1 = datetime(y1, 4, 1, 0, 0, 0)
                    t2 = datetime.now()
                else:
                    t2 = datetime.now()
                    t1 = datetime(t2.year, 4, 1, 0, 0, 0)
            elif re.search(self.EXPR_Q3_YEAR, query):
                # print("EXPR_Q3_YEAR")
                # T年7月1日——至今	
                match = re.search(self.EXPR_Q3_YEAR, query)
                if match.group(1):
                    y1 = int(match.group(1))
                    y1 = y1 if y1 > 2000 else 2000 + y1
                    t1 = datetime(y1, 7, 1, 0, 0, 0)
                    t2 = datetime.now()
                else:
                    t2 = datetime.now()
                    t1 = datetime(t2.year, 7, 1, 0, 0, 0)
            elif re.search(self.EXPR_Q4_YEAR, query):
                # print("EXPR_Q4_YEAR")
                # T年10月1日——至今
                match = re.search(self.EXPR_Q4_YEAR, query)
                if match.group(1):
                    y1 = int(match.group(1))
                    y1 = y1 if y1 > 2000 else 2000 + y1
                    t1 = datetime(y1, 10, 1, 0, 0, 0)
                    t2 = datetime.now()
                else:
                    t2 = datetime.now()
                    t1 = datetime(t2.year, 10, 1, 0, 0, 0)
            elif re.search(self.EXPR_RECENTS_YEAR, query):
                # print("EXPR_RECENTS_YEAR")
                # T-x年1月1日——至今
                match = re.search(self.EXPR_RECENTS_YEAR, query)
                y1 = int(match.group(1))
                t2 = datetime.now()
                t1 = datetime(t2.year-y1, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_YEAR, query):
                # print("EXPR_YEAR")
                # x年1月1日——至今
                match = re.search(self.EXPR_YEAR, query)
                y1 = int(match.group(1))
                y1 = y1 if y1 > 2000 else 2000 + y1
                t1 = datetime(y1, 1, 1, 0, 0, 0)
                t2 = datetime.now()
            elif re.search(self.EXPR_LAST_YEAR, query):
                # print("EXPR_LAST_YEAR")
                # T-1年1月1日——至今
                t2 = datetime.now()
                t1 = datetime(t2.year-1, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_RECENT_YEAR, query):
                # print("EXPR_RECENT_YEAR")
                # T-3年1月1日——至今
                t2 = datetime.now()
                t1 = datetime(t2.year-3, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_OVER_YEAR, query):
                # print("EXPR_OVER_YEAR")
                # T-10年1月1日——至今
                t2 = datetime.now()
                t1 = datetime(t2.year-10, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_THIS_YEAR, query):
                # print("EXPR_THIS_YEAR")
                # T年1月1日——至今
                t2 = datetime.now()
                t1 = datetime(t2.year, 1, 1, 0, 0, 0)
            elif re.search(self.EXPR_YEAR_REPORT, query):
                # print("EXPR_YEAR_REPORT")
                # T年-365——至今	
                t2 = datetime.now()
                t1 = t2 - timedelta(days=365)
            # 月
            elif re.search(self.EXPR_MONTH_MONTH, query):
                # print("EXPR_MONTH_MONTH")
                # 	T年x月1日——T年y月31日
                match = re.search(self.EXPR_MONTH_MONTH, query)
                m1 = int(match.group(1))
                m2 = int(match.group(2))
                t1 = datetime.now()
                print(m1, m2)
                t1 = datetime(t1.year, m1, 1, 0, 0, 0)
                t2 = datetime(t1.year, m2, 31, 23, 59, 59)
            elif re.search(self.EXPR_MONTH_DAY, query):
                # print("EXPR_MONTH_DAY")
                # T年x月x日——至今
                match = re.search(self.EXPR_MONTH_DAY, query)
                m1 = int(match.group(1))
                d1 = int(match.group(2))
                t1 = datetime.now()
                t1 = datetime(t1.year, m1, d1, 0, 0, 0)
                t2 = datetime.now()
            elif re.search(self.EXPR_RECENTS_MONTH, query):
                # print("EXPR_RECENTS_MONTH")
                # T-x月1日——至今
                match = re.search(self.EXPR_RECENTS_MONTH, query)
                m1 = int(match.group(1))
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, 1, 0, 0, 0)
                t1 = t1 - timedelta(days=30 * m1)
                t2 = datetime.now()
            elif re.search(self.EXPR_MONTH, query):
                # print("EXPR_MONTH")
                # T年x月1日——至今
                match = re.search(self.EXPR_MONTH, query)
                m1 = int(match.group(1))
                t1 = datetime.now()
                t1 = datetime(t1.year, m1, 1, 0, 0, 0)
                t2 = datetime.now()
            elif re.search(self.EXPR_LAST_MONTH, query):
                # print("EXPR_LAST_MONTH")
                # 	T年T-1月1日——至今	
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, 1, 0, 0, 0)
                t1 = t1 - timedelta(days=30)
                t2 = datetime.now()
            elif re.search(self.EXPR_THIS_MONTH, query):
                # print("EXPR_THIS_MONTH")
                # T年T月1日——至今
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, 1, 0, 0, 0)
                t2 = datetime.now()
            # 周
            elif re.search(self.EXPR_LAST_WEEK, query):
                # print("EXPR_LAST_WEEK")
                t1 = datetime.now()
                t1 = t1 - timedelta(days=14)
                t2 = datetime.now()
            elif re.search(self.EXPR_THIS_WEEK, query):
                # print("EXPR_THIS_WEEK")
                t1 = datetime.now()
                t1 = t1 - timedelta(days=7)
                t2 = datetime.now()
            # 日
            elif re.search(self.EXPR_LAST_DAY, query):
                # print("EXPR_LAST_DAY")
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
                t2 = datetime(t1.year, t1.month, t1.day, 23, 59, 59)
                t1 = t1 - timedelta(days=1)
            elif re.search(self.EXPR_LAST2_DAY, query):
                # print("EXPR_LAST2_DAY")
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
                t2 = datetime(t1.year, t1.month, t1.day, 23, 59, 59)
                t1 = t1 - timedelta(days=2)
            elif re.search(self.EXPR_DAY, query):
                # print("EXPR_DAY")
                match = re.search(self.EXPR_DAY, query)
                d1 = int(match.group(1))
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
                t1 = t1 - timedelta(days=d1)
                t2 = datetime.now()
            elif re.search(self.EXPR_THIS_DAY, query):
                # print("EXPR_THIS_DAY")
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
                t2 = datetime(t1.year, t1.month, t1.day, 23, 59, 59)
            elif re.search(self.EXPR_LATEST, query):
                # print("EXPR_LATEST")
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
                t1 = t1 - timedelta(days=30)
                t2 = datetime.now()
            elif re.search(self.EXPR_HISTORY, query):
                # print("EXPR_HISTORY")
                t1 = datetime.now()
                t1 = t1 - timedelta(days=365*5)
                t2 = datetime.now()
            else:
                # 默认最近半年
                # print("EXPR_DEFAULT")
                t1 = datetime.now()
                t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
                t1 = t1 - timedelta(days=180)
                t2 = datetime.now()
                return t1, t2
        except:
            # 默认最近半年
            # print("EXPR_DEFAULT")
            t1 = datetime.now()
            t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
            t1 = t1 - timedelta(days=180)
            t2 = datetime.now()
            return t1, t2
        
        if t1 > t2:
            # print("EXPR_DEFAULT")
            t1 = datetime.now()
            t1 = datetime(t1.year, t1.month, t1.day, 0, 0, 0)
            t1 = t1 - timedelta(days=180)
            t2 = datetime.now()
        if t1 > datetime.now(): # 避免询问后面时间
            cur = datetime.now()
            t1 = cur - timedelta(days=180)

        return t1, t2

    def is_within_half_year(self, start_time):
        """判断 start_time 是否在最近180天内

        Args:
            start_time: datetime 对象或 None

        Returns:
            bool: True 表示在近半年内，False 表示超过半年
        """
        if start_time is None:
            return True  # 默认情况视为近半年
        half_year_ago = datetime.now() - timedelta(days=180)
        return start_time >= half_year_ago

if __name__ == '__main__':
    ef = EffectivenessHelper()
    t1, t2 = ef.getTimeByRule("工业富联2024年一季度营业收入是多少？")
    print(t1)
    print(t2)