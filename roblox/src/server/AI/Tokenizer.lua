--!strict
-- UTF-8-aware apostrophe tokenizer with byte offsets, matching Python training.
local Tokenizer = {}

local FNV_OFFSET = 2166136261
local UINT32 = 4294967296

local function isAlphaNumeric(byte: number?): boolean
	if byte == nil then
		return false
	end
	return (byte >= 48 and byte <= 57)
		or (byte >= 65 and byte <= 90)
		or (byte >= 97 and byte <= 122)
		or byte == 95
end

local function apostropheLength(text: string, index: number): number
	if string.byte(text, index) == 39 then
		return 1
	end
	-- UTF-8 bytes for the right single quotation mark used by curly contractions: ’
	if string.byte(text, index) == 0xE2
		and string.byte(text, index + 1) == 0x80
		and string.byte(text, index + 2) == 0x99
	then
		return 3
	end
	return 0
end

local function multiplyFNVPrime(value: number): number
	-- 0x01000193 split into 16-bit limbs to avoid double-precision overflow.
	local low = bit32.band(value, 0xFFFF)
	local high = bit32.rshift(value, 16)
	local lowProduct = low * 403
	local middle = high * 403 + low * 256
	return (lowProduct + bit32.band(middle, 0xFFFF) * 65536) % UINT32
end

function Tokenizer.hash(value: string): number
	local result = FNV_OFFSET
	for index = 1, #value do
		result = bit32.bxor(result, string.byte(value, index))
		result = multiplyFNVPrime(result)
	end
	return result
end

function Tokenizer.ngramBuckets(word: string, bucketCount: number, limit: number?): {number}
	assert(bucketCount >= 2, "bucketCount must be at least 2")
	limit = limit or 16
	local bounded = "^" .. word .. "$"
	local result = {}
	for size = 3, 4 do
		for startIndex = 1, #bounded - size + 1 do
			local ngram = string.sub(bounded, startIndex, startIndex + size - 1)
			table.insert(result, 1 + Tokenizer.hash(ngram) % (bucketCount - 1))
			if #result >= limit then
				return result
			end
		end
	end
	return result
end

export type Token = {
	text: string,
	normalized: string,
	start: number,
	finish: number,
}

function Tokenizer.tokenize(text: string, maxTokens: number?): {Token}
	assert(type(text) == "string", "text must be a string")
	maxTokens = maxTokens or 32
	assert(maxTokens >= 0, "maxTokens must be non-negative")

	local tokens = {}
	local cursor = 1
	while cursor <= #text and #tokens < maxTokens do
		while cursor <= #text and not isAlphaNumeric(string.byte(text, cursor)) do
			cursor += 1
		end
		if cursor > #text then
			break
		end

		local startIndex = cursor
		while cursor <= #text and isAlphaNumeric(string.byte(text, cursor)) do
			cursor += 1
		end
		local joinerLength = apostropheLength(text, cursor)
		if joinerLength > 0 and isAlphaNumeric(string.byte(text, cursor + joinerLength)) then
			cursor += joinerLength
			while cursor <= #text and isAlphaNumeric(string.byte(text, cursor)) do
				cursor += 1
			end
		end

		local finishIndex = cursor - 1
		local surface = string.sub(text, startIndex, finishIndex)
		table.insert(tokens, {
			text = surface,
			normalized = string.lower((string.gsub(surface, "’", "'"))),
			start = startIndex,
			finish = finishIndex,
		})
	end
	return tokens
end

return Tokenizer
