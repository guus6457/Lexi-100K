--!strict
--!native
-- LoafRBX int8 GRU inference. All generation runs locally on the Roblox server.

local EncodingService = game:GetService("EncodingService")
local HttpService = game:GetService("HttpService")

local payload = HttpService:JSONDecode(require(script.Parent.ModelWeights))
assert(payload.format == "LoafRBX-int8-v1", "Unsupported LoafRBX weights")

type Tensor = { data: buffer, scale: number, shape: { number } }
type GenerateOptions = { maxNewTokens: number?, temperature: number?, topK: number?, seed: number? }

local tensors: { [string]: Tensor } = {}
for name, encoded in payload.tensors do
	tensors[name] = {
		data = EncodingService:Base64Decode(buffer.fromstring(encoded.data)),
		scale = encoded.scale,
		shape = encoded.shape,
	}
end

local tokens: { string } = payload.tokens
local vocabulary: { [string]: number } = {}
for index, token in tokens do
	vocabulary[token] = index - 1 -- exported IDs are zero-based
end

local config = payload.config
local EMBEDDING = config.embedding_dim
local HIDDEN = config.hidden_dim
local VOCAB = config.vocab_size
local SPECIAL = payload.special

local function value(tensor: Tensor, index: number): number
	return buffer.readi8(tensor.data, index) * tensor.scale
end

local function tokenize(text: string): { string }
	text = string.lower(string.gsub(text, "’", "'"))
	local result = {}
	local characters = {}
	for _, codepoint in utf8.codes(text) do
		table.insert(characters, utf8.char(codepoint))
	end
	local current = ""
	local function flush()
		if #current > 0 then
			table.insert(result, current)
			current = ""
		end
	end
	for index, char in characters do
		local byte = if #char == 1 then string.byte(char) else 0
		local word = (byte >= 48 and byte <= 57) or (byte >= 97 and byte <= 122) or char == "_"
		local nextChar = characters[index + 1]
		local nextByte = if nextChar and #nextChar == 1 then string.byte(nextChar) else 0
		local nextIsWord = nextByte and ((nextByte >= 48 and nextByte <= 57) or (nextByte >= 97 and nextByte <= 122) or nextChar == "_")
		local apostrophe = char == "'" and #current > 0 and nextIsWord
		if word or apostrophe then
			current ..= char
		elseif not string.match(char, "%s") then
			flush()
			table.insert(result, char)
		else
			flush()
		end
	end
	flush()
	return result
end

local function encode(text: string): { number }
	local ids = {}
	for _, token in tokenize(text) do
		table.insert(ids, vocabulary[token] or SPECIAL.unk)
	end
	return ids
end

local function sigmoid(x: number): number
	if x >= 0 then
		return 1 / (1 + math.exp(-x))
	end
	local exponent = math.exp(x)
	return exponent / (1 + exponent)
end

local embedding = tensors["embedding.weight"]
local weightInput = tensors["gru.weight_ih_l0"]
local weightHidden = tensors["gru.weight_hh_l0"]
local biasInput = tensors["gru.bias_ih_l0"]
local biasHidden = tensors["gru.bias_hh_l0"]
local normWeight = tensors["norm.weight"]
local normBias = tensors["norm.bias"]
local outputWeight = tensors["output.weight"]
local outputBias = tensors["output.bias"]

local function gruStep(tokenId: number, previous: { number }): { number }
	local reset: { number } = table.create(HIDDEN)
	local update: { number } = table.create(HIDDEN)
	local candidate: { { number } } = table.create(HIDDEN)
	local embeddingOffset = tokenId * EMBEDDING
	for row = 0, HIDDEN - 1 do
		local sums: { { number } } = table.create(3)
		for gate = 0, 2 do
			local gateRow = gate * HIDDEN + row
			local inputSum = value(biasInput, gateRow)
			local hiddenSum = value(biasHidden, gateRow)
			local inputOffset = gateRow * EMBEDDING
			local hiddenOffset = gateRow * HIDDEN
			for column = 0, EMBEDDING - 1 do
				inputSum += value(weightInput, inputOffset + column) * value(embedding, embeddingOffset + column)
			end
			for column = 0, HIDDEN - 1 do
				hiddenSum += value(weightHidden, hiddenOffset + column) * previous[column + 1]
			end
			sums[gate + 1] = { inputSum, hiddenSum }
		end
		reset[row + 1] = sigmoid(sums[1][1] + sums[1][2])
		update[row + 1] = sigmoid(sums[2][1] + sums[2][2])
		candidate[row + 1] = sums[3]
	end
	local hidden = table.create(HIDDEN)
	for row = 1, HIDDEN do
		local candidateParts = candidate[row]
		local nextValue = math.tanh(candidateParts[1] + reset[row] * candidateParts[2])
		hidden[row] = (1 - update[row]) * nextValue + update[row] * previous[row]
	end
	return hidden
end

local function logits(hidden: { number }): { number }
	local mean = 0
	for index = 1, HIDDEN do mean += hidden[index] end
	mean /= HIDDEN
	local variance = 0
	for index = 1, HIDDEN do variance += (hidden[index] - mean) ^ 2 end
	local inverseStd = 1 / math.sqrt(variance / HIDDEN + 1e-5)
	local normalized = table.create(HIDDEN)
	for index = 0, HIDDEN - 1 do
		normalized[index + 1] = (hidden[index + 1] - mean) * inverseStd * value(normWeight, index) + value(normBias, index)
	end
	local scores = table.create(VOCAB)
	for row = 0, VOCAB - 1 do
		local score = value(outputBias, row)
		local offset = row * HIDDEN
		for column = 0, HIDDEN - 1 do
			score += value(outputWeight, offset + column) * normalized[column + 1]
		end
		scores[row + 1] = score
	end
	return scores
end

local function sample(scores: { number }, temperature: number, topK: number, random: Random): number
	for _, id in { SPECIAL.pad, SPECIAL.bos, SPECIAL.user, SPECIAL.assistant, SPECIAL.unk } do
		scores[id + 1] = -math.huge
	end
	local best = table.create(topK)
	for id = 0, VOCAB - 1 do
		local score = scores[id + 1] / math.max(temperature, 0.05)
		local position = #best + 1
		for index, entry in best do
			if score > entry.score then position = index break end
		end
		if position <= topK then
			table.insert(best, position, { id = id, score = score })
			if #best > topK then table.remove(best) end
		end
	end
	local maximum, total = best[1].score, 0
	for _, entry in best do entry.weight = math.exp(entry.score - maximum) total += entry.weight end
	local choice, cumulative = random:NextNumber() * total, 0
	for _, entry in best do
		cumulative += entry.weight
		if choice <= cumulative then return entry.id end
	end
	return best[#best].id
end

local function decode(ids: { number }): string
	local words = {}
	for _, id in ids do table.insert(words, tokens[id + 1]) end
	local text = table.concat(words, " ")
	text = string.gsub(text, "%s+([%.,%!%?%;%:%)%]%}])", "%1")
	text = string.gsub(text, "([%(%[%{])%s+", "%1")
	return text
end

local LoafModel = {}

function LoafModel.generate(prompt: string, options: GenerateOptions?): string
	options = options or {}
	local promptIds = encode(prompt)
	while #promptIds > 48 do table.remove(promptIds, 1) end
	local sequence = { SPECIAL.bos, SPECIAL.user }
	for _, id in promptIds do table.insert(sequence, id) end
	table.insert(sequence, SPECIAL.assistant)
	local hidden = table.create(HIDDEN, 0)
	for _, id in sequence do hidden = gruStep(id, hidden) end
	local generated = {}
	local random = Random.new(options.seed or 7)
	for _ = 1, options.maxNewTokens or 24 do
		local id = sample(logits(hidden), options.temperature or 0.6, options.topK or 40, random)
		if id == SPECIAL.eos then break end
		table.insert(generated, id)
		hidden = gruStep(id, hidden)
	end
	return decode(generated)
end

function LoafModel.tokenize(text: string): { string }
	return tokenize(text)
end

return table.freeze(LoafModel)

