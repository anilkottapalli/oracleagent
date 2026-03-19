from module_agents import get_module_spec

invoice_spec = get_module_spec("AP")
invoice_prompt = invoice_spec.system_prompt
