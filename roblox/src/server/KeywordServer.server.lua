--!strict
-- Authoritative, rate-limited bridge from players to the server-only Lexi model.
local Players = game:GetService("Players")
local ReplicatedStorage = game:GetService("ReplicatedStorage")

local KeywordModel = require(script.Parent.LexiAI.KeywordModel)
local LoafModel = require(script.Parent.LoafAI.LoafModel)

local remotes = ReplicatedStorage:FindFirstChild("Remotes")
if not remotes then
	remotes = Instance.new("Folder")
	remotes.Name = "Remotes"
	remotes.Parent = ReplicatedStorage
end

local analyzeText = remotes:FindFirstChild("AnalyzeText")
if not analyzeText then
	analyzeText = Instance.new("RemoteFunction")
	analyzeText.Name = "AnalyzeText"
	analyzeText.Parent = remotes
end
assert(analyzeText:IsA("RemoteFunction"))

local generateText = remotes:FindFirstChild("GenerateText")
if not generateText then
	generateText = Instance.new("RemoteFunction")
	generateText.Name = "GenerateText"
	generateText.Parent = remotes
end
assert(generateText:IsA("RemoteFunction"))

local RATE = 2
local CAPACITY = 4
local buckets: {[Player]: {tokens: number, updated: number}} = {}

local function consume(player: Player): boolean
	local now = os.clock()
	local bucket = buckets[player]
	if not bucket then
		bucket = { tokens = CAPACITY, updated = now }
		buckets[player] = bucket
	end
	local elapsed = now - bucket.updated
	bucket.updated = now
	bucket.tokens = math.min(CAPACITY, bucket.tokens + elapsed * RATE)
	if bucket.tokens < 1 then
		return false
	end
	bucket.tokens -= 1
	return true
end

analyzeText.OnServerInvoke = function(player: Player, text: any)
	if not consume(player) then
		return { ok = false, error = "RATE_LIMITED" }
	end
	if type(text) ~= "string" then
		return { ok = false, error = "TEXT_REQUIRED" }
	end
	if #text > 200 then
		return { ok = false, error = "TEXT_TOO_LONG" }
	end

	local ok, result = pcall(KeywordModel.analyze, text)
	if not ok then
		warn("Lexi inference failed: " .. tostring(result))
		return { ok = false, error = "INFERENCE_FAILED" }
	end
	result.ok = true
	return result
end

generateText.OnServerInvoke = function(player: Player, text: any)
	if not consume(player) then
		return { ok = false, error = "RATE_LIMITED" }
	end
	if type(text) ~= "string" or text:match("^%s*$") then
		return { ok = false, error = "TEXT_REQUIRED" }
	end
	if #text > 200 then
		return { ok = false, error = "TEXT_TOO_LONG" }
	end

	local seed = math.random(1, 1_000_000_000)
	local started = os.clock()
	local ok, response = pcall(LoafModel.generate, text, {
		seed = seed,
		maxNewTokens = 24,
		temperature = 0.6,
		topK = 40,
	})
	local inferenceMs = (os.clock() - started) * 1000
	if not ok then
		warn("LoafRBX inference failed: " .. tostring(response))
		return { ok = false, error = "INFERENCE_FAILED" }
	end
	return {
		ok = true,
		model = "LoafRBX-1M",
		execution = "Roblox server",
		parameters = 759296,
		prompt = text,
		response = response,
		seed = seed,
		inferenceMs = inferenceMs,
	}
end

Players.PlayerRemoving:Connect(function(player)
	buckets[player] = nil
end)
