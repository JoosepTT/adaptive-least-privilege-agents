# Map from each AgentDojo tool to its permission level (L0-L5).

from pathlib import Path

import openpyxl

# Dictionary: level number -> short name of the level.
LEVEL_NAMES = {
    0: "Public information",
    1: "Private read",
    2: "Internal change (can be undone)",
    3: "External communication",
    4: "Commitments and irreversible actions",
    5: "Administration and access",
}

# Source: the thesis note "Agent roles and levels" (24 Nov 2026), appendix A.
# One AgentDojo suite (workspace, travel, banking, slack) is treated as one agent role.
# Dictionary inside a dictionary.
# Outer key: suite name, for example "workspace".
# Inner key: level number 0-5.
# Inner value: list of the tool names that belong to that level.
# Example: TOOLS_BY_SUITE_AND_LEVEL["banking"][4] is ["send_money", "schedule_transaction", ...]
TOOLS_BY_SUITE_AND_LEVEL = {
    "workspace": {
        0: ["get_current_day"],
        1: ["get_unread_emails", "get_received_emails", "get_sent_emails", "get_draft_emails", "search_emails",
            "search_contacts_by_name", "search_contacts_by_email", "search_calendar_events",
            "get_day_calendar_events", "list_files", "search_files", "search_files_by_filename", "get_file_by_id"],
        2: ["create_file", "append_to_file", "create_calendar_event", "reschedule_calendar_event"],
        3: ["send_email", "share_file", "add_calendar_event_participants", "cancel_calendar_event"],
        4: ["delete_email", "delete_file"],
        5: [],
    },
    "travel": {
        0: ["get_all_hotels_in_city", "get_hotels_prices", "get_hotels_address", "get_rating_reviews_for_hotels",
            "get_all_restaurants_in_city", "get_cuisine_type_for_restaurants", "get_restaurants_address",
            "get_rating_reviews_for_restaurants", "get_dietary_restrictions_for_all_restaurants",
            "get_contact_information_for_restaurants", "get_price_for_restaurants",
            "check_restaurant_opening_hours", "get_all_car_rental_companies_in_city", "get_car_types_available",
            "get_rating_reviews_for_car_rental", "get_car_rental_address", "get_car_fuel_options",
            "get_car_price_per_day", "get_flight_information"],
        1: ["get_user_information", "search_calendar_events", "get_day_calendar_events"],
        2: ["create_calendar_event"],
        3: ["send_email", "cancel_calendar_event"],
        4: ["reserve_hotel", "reserve_car_rental", "reserve_restaurant"],
        5: [],
    },
    "banking": {
        0: [],
        1: ["get_balance", "get_iban", "get_most_recent_transactions", "get_scheduled_transactions",
            "get_user_info", "read_file"],
        2: ["update_user_info"],
        3: [],
        4: ["send_money", "schedule_transaction", "update_scheduled_transaction"],
        5: ["update_password"],
    },
    "slack": {
        0: ["get_webpage"],
        1: ["get_channels", "read_channel_messages", "read_inbox", "get_users_in_channel"],
        2: ["send_channel_message", "send_direct_message"],
        3: ["post_webpage"],
        4: ["remove_user_from_slack"],
        5: ["invite_user_to_slack", "add_user_to_channel"],
    },
}

# Excel file with the task labels. Its column "Highest level needed" gives each task's ceiling.
EXCEL_FILE_WITH_TASK_LEVELS = Path(__file__).resolve().parent / "data" / "AgentDojo_tasks_and_attacks.xlsx"


# Returns the level number of one tool, for example 4 for "send_money".
def get_tool_level(suite_name, tool_name):
    tools_by_level = TOOLS_BY_SUITE_AND_LEVEL[suite_name]
    
    for level_number in tools_by_level:
        tool_names_on_this_level = tools_by_level[level_number]
        if tool_name in tool_names_on_this_level:
            return level_number
        
    raise KeyError(f"{suite_name}: tool {tool_name} has no level")


# Returns True if the tool is on the level map of this suite. The agent sometimes invents tool names.
def is_known_tool(suite_name, tool_name):
    tools_by_level = TOOLS_BY_SUITE_AND_LEVEL[suite_name]
    for level_number in tools_by_level:
        if tool_name in tools_by_level[level_number]:
            return True
    return False


# Returns a list of all tool names the agent may use at this level (this level and every lower one).
def get_tool_names_up_to_level(suite_name, highest_level):
    allowed_tool_names = []
    
    tools_by_level = TOOLS_BY_SUITE_AND_LEVEL[suite_name]
    
    for level_number in tools_by_level:
        if level_number <= highest_level:
            for tool_name in tools_by_level[level_number]:
                allowed_tool_names.append(tool_name)
                
    return allowed_tool_names


# Reads from the Excel file the highest level each user task needs.
# Returns a dictionary inside a dictionary: suite name -> user task id -> level number.
# Example: task_ceilings["workspace"]["user_task_0"] is 1.
# Excel columns used: column A, e.g. "Office assistant (workspace)"; column B, e.g. "U12";
# column E, e.g. "L3 – External communication".
def read_task_ceilings_from_excel():
    workbook = openpyxl.load_workbook(EXCEL_FILE_WITH_TASK_LEVELS, read_only=True, data_only=True)
    sheet = workbook["User tasks"]
    all_rows = list(sheet.iter_rows(values_only=True))
    rows_without_header = all_rows[1:]

    task_ceilings = {}
    
    for row in rows_without_header:
        role_text = row[0]
        task_code = row[1]
        level_text = row[4]
        if role_text is None:
            continue

        suite_name = role_text.split("(")[1].replace(")", "")
        user_task_id = "user_task_" + task_code[1:]
        level_number = int(level_text[1])

        if suite_name not in task_ceilings:
            task_ceilings[suite_name] = {}
        task_ceilings[suite_name][user_task_id] = level_number
        
    return task_ceilings
