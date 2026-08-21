--!strict
-- Minimal deterministic test harness for isolated ModuleScripts.
local ServerStorage = game:GetService("ServerStorage")

local expect = {}
function expect.equal(actual: any, expected: any)
	if actual ~= expected then error(string.format("expected %s, got %s", tostring(expected), tostring(actual)), 2) end
end
function expect.truthy(value: any)
	if not value then error("expected a truthy value", 2) end
end
function expect.falsy(value: any)
	if value then error("expected a falsy value", 2) end
end
function expect.near(actual: number, expected: number, tolerance: number?)
	tolerance = tolerance or 1e-6
	if math.abs(actual - expected) > tolerance then
		error(string.format("expected %.8f within %.8f of %.8f", actual, tolerance, expected), 2)
	end
end
function expect.throws(callback: () -> ())
	local ok = pcall(callback)
	if ok then error("expected function to throw", 2) end
end

return function(filter: string?)
	local totals = { run = 0, passed = 0, failed = 0 }
	for _, module in ipairs(ServerStorage.UnitTest.Cases:GetChildren()) do
		if module:IsA("ModuleScript") and (filter == nil or string.find(module.Name, filter, 1, true)) then
			local register = require(module)
			local t = { expect = expect }
			function t.test(name: string, callback: () -> ())
				totals.run += 1
				local ok, message = pcall(callback)
				if ok then
					totals.passed += 1
					print(string.format("[PASS] %s > %s", module.Name, name))
				else
					totals.failed += 1
					warn(string.format("[FAIL] %s > %s | %s", module.Name, name, tostring(message)))
				end
			end
			register(t)
		end
	end
	print(string.format("[SUMMARY] %d run, %d passed, %d failed", totals.run, totals.passed, totals.failed))
	return totals
end

