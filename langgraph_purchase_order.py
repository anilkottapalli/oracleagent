from module_agents import get_module_spec

purchase_order_spec = get_module_spec("PO")
purchase_order_prompt = purchase_order_spec.system_prompt
