--!strict
-- Lexi v2 UI built with Roblox Foundation, React, ReactRoblox, and BuilderIcons.
local Players = game:GetService("Players")
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local HttpService = game:GetService("HttpService")
local TweenService = game:GetService("TweenService")
local Workspace = game:GetService("Workspace")

local Packages = ReplicatedStorage:WaitForChild("Packages")
local BuilderIcons = require(Packages:WaitForChild("BuilderIcons"))
local Foundation = require(Packages:WaitForChild("Foundation"))
local React = require(Packages:WaitForChild("React"))
local ReactRoblox = require(Packages:WaitForChild("ReactRoblox"))

local analyzeText = ReplicatedStorage:WaitForChild("Remotes"):WaitForChild("AnalyzeText") :: RemoteFunction
local generateText = ReplicatedStorage:WaitForChild("Remotes"):WaitForChild("GenerateText") :: RemoteFunction
local playerGui = Players.LocalPlayer:WaitForChild("PlayerGui")

local Badge = Foundation.Badge
local Button = Foundation.Button
local Empty = Foundation.Empty
local FoundationProvider = Foundation.FoundationProvider
local Text = Foundation.Text
local TextInput = Foundation.TextInput
local View = Foundation.View

local BadgeVariant = Foundation.Enums.BadgeVariant
local ButtonVariant = Foundation.Enums.ButtonVariant
local ControlState = Foundation.Enums.ControlState
local InputSize = Foundation.Enums.InputSize
local Theme = Foundation.Enums.Theme

local CORE_BACKGROUND = Color3.fromHex("#191B1C")
local CORE_SURFACE = Color3.fromHex("#2C2E30")
local CORE_BORDER = Color3.fromHex("#393B3D")
local CORE_TEXT = Color3.fromHex("#FFFFFF")
local CORE_MUTED = Color3.fromHex("#A7A7A7")
local CORE_BLUE = Color3.fromHex("#00A2FF")
local CORE_GREEN = Color3.fromHex("#00E676")

local ENTITY_COLORS: {[string]: Color3} = {
	FOOD = CORE_GREEN,
	GAME = Color3.fromHex("#FF5C5C"),
	ANIMAL = Color3.fromHex("#FFD166"),
	PERSON = CORE_BLUE,
	PLACE = Color3.fromHex("#FF9F40"),
	TIME = Color3.fromHex("#B48CFF"),
	OBJECT = Color3.fromHex("#4DD0E1"),
	ITEM = Color3.fromHex("#FF7EB6"),
	ACTIVITY = Color3.fromHex("#A3E635"),
	EMOTION = Color3.fromHex("#FF6B8A"),
	OTHER = CORE_MUTED,
}

local SUPPORTED_TYPES: {[string]: boolean} = {
	FOOD = true,
	GAME = true,
	ANIMAL = true,
	PERSON = true,
	PLACE = true,
	TIME = true,
	OBJECT = true,
	ITEM = true,
	ACTIVITY = true,
	EMOTION = true,
	OTHER = true,
}

local RANDOM_EXAMPLES = {
	"Alex ate sushi in Tokyo tonight",
	"Maya ordered pizza in Paris today",
	"Sam brought tacos to London yesterday",
	"Jordan found cake at the beach this morning",
	"Riley shared pasta with Alex on Friday",
	"Taylor bought sushi near New York tonight",
	"Casey ate a burger in Tokyo yesterday",
	"Morgan baked cookies for Jamie today",
	"Avery found an apple at school this afternoon",
	"Quinn ordered a sandwich in Paris tomorrow",
	"Jamie visited Paris on Monday",
	"Charlie moved to London last summer",
	"Robin met Alex in Amsterdam today",
	"Cameron saw Jordan at the airport tonight",
	"Skyler traveled to Tokyo yesterday",
	"Maya will visit Tokyo tomorrow morning",
	"Sam waited at the park on Friday",
	"Riley walked along the beach this evening",
	"Taylor arrived in Paris at noon",
	"Morgan left London at midnight",
	"I played Minecraft after school",
	"Want to join BedWars tonight",
	"The Fortnite update looks awesome",
	"My dog is sleeping",
	"A fox ran through the park",
	"The rabbit ate my carrot",
	"My keyboard stopped working",
	"I left my camera on the table",
	"Someone took my bicycle",
	"I earned a new badge",
	"Put the potion in your backpack",
	"The sword and shield are mine",
	"Coding makes me happy",
	"We went swimming yesterday",
	"Racing was exciting",
	"I feel really confused",
	"The dark room made me scared",
	"After running I felt tired",
	"Alex played Roblox with Riley on Friday",
	"My dog stole a cookie from Jordan",
	"Tomorrow Sam will bring the camera",
	"I lost my ticket near the stadium",
	"Quinn bought sushi at the mall",
	"The laptop is inside the backpack",
	"Please wait a moment",
	"How are you doing",
	"Please wait for me",
	"That sounds really good",
	"We should try again",
	"Can you hear me",
}

assert(#RANDOM_EXAMPLES == 50, "Lexi's random prompt library must contain exactly 50 examples")
local promptRandom = Random.new()

type Keyword = {
	word: string,
	normalized: string,
	start: number,
	finish: number,
	type: string,
	typeConfidence: number,
}

type Analysis = {
	text: string,
	keywords: {Keyword},
}

type Generation = {
	model: string,
	execution: string,
	parameters: number,
	prompt: string,
	response: string,
	seed: number,
	inferenceMs: number,
}

type ChatMessage = {
	role: "user" | "assistant",
	text: string,
}

local function colorStyle(color: Color3, transparency: number?): any
	return {
		Color3 = color,
		Transparency = transparency or 0,
	}
end

local function fontStyle(size: number): any
	return {
		Font = Enum.Font.BuilderSansMedium,
		FontSize = size,
		LineHeight = 1.1,
	}
end

local function escapeRichText(value: string): string
	local escaped = value:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;")
	return escaped
end

local function prettyJson(value: any, depth: number?): string
	local level = depth or 0
	local valueType = type(value)
	if valueType == "string" then
		return HttpService:JSONEncode(value)
	elseif valueType == "number" or valueType == "boolean" then
		return tostring(value)
	elseif valueType ~= "table" then
		return "null"
	end

	local indent = string.rep("  ", level)
	local childIndent = string.rep("  ", level + 1)
	local isArray = #value > 0
	local pieces = {}
	if isArray then
		for _, child in ipairs(value) do
			table.insert(pieces, childIndent .. prettyJson(child, level + 1))
		end
		return if #pieces == 0 then "[]" else "[\n" .. table.concat(pieces, ",\n") .. "\n" .. indent .. "]"
	end

	local keys = {}
	for key in pairs(value) do
		table.insert(keys, tostring(key))
	end
	table.sort(keys)
	for _, key in ipairs(keys) do
		table.insert(pieces, childIndent .. HttpService:JSONEncode(key) .. ": " .. prettyJson(value[key], level + 1))
	end
	return if #pieces == 0 then "{}" else "{\n" .. table.concat(pieces, ",\n") .. "\n" .. indent .. "}"
end

local function supportedKeywords(keywords: {Keyword}?): {Keyword}
	local result = {}
	for _, keyword in ipairs(keywords or {}) do
		if SUPPORTED_TYPES[keyword.type] then
			table.insert(result, keyword)
		end
	end
	return result
end

local function highlightedText(text: string, keywords: {Keyword}): string
	local pieces = {}
	local cursor = 1
	for _, keyword in ipairs(keywords) do
		table.insert(pieces, escapeRichText(string.sub(text, cursor, keyword.start - 1)))
		local word = escapeRichText(string.sub(text, keyword.start, keyword.finish))
		local color = ENTITY_COLORS[keyword.type]
		table.insert(pieces, string.format(
			'<font color="#%02X%02X%02X"><b>%s</b></font>',
			math.round(color.R * 255),
			math.round(color.G * 255),
			math.round(color.B * 255),
			word
		))
		cursor = keyword.finish + 1
	end
	table.insert(pieces, escapeRichText(string.sub(text, cursor)))
	return table.concat(pieces)
end

local function KeywordNode(props: {
	keyword: Keyword,
	layoutOrder: number,
	selected: boolean,
	onActivated: () -> (),
}): React.ReactElement
	local keyword = props.keyword
	local categoryColor = ENTITY_COLORS[keyword.type]
	local hovered, setHovered = React.useState(false)
	local groupRef = React.useRef(nil :: CanvasGroup?)
	local scaleRef = React.useRef(nil :: UIScale?)
	local selectionReady = React.useRef(false)
	local confidence = math.clamp(math.floor(keyword.typeConfidence * 100 + 0.5), 0, 100)

	React.useEffect(function()
		local alive = true
		local tween: Tween? = nil
		task.delay((props.layoutOrder - 1) * 0.045, function()
			if not alive or not groupRef.current or not scaleRef.current then return end
			tween = TweenService:Create(
				groupRef.current,
				TweenInfo.new(0.24, Enum.EasingStyle.Quad, Enum.EasingDirection.Out),
				{ GroupTransparency = 0 }
			)
			local scaleTween = TweenService:Create(
				scaleRef.current,
				TweenInfo.new(0.28, Enum.EasingStyle.Back, Enum.EasingDirection.Out),
				{ Scale = 1 }
			)
			tween:Play()
			scaleTween:Play()
		end)
		return function()
			alive = false
			if tween then tween:Cancel() end
		end
	end, {})

	React.useEffect(function()
		if not selectionReady.current then
			selectionReady.current = true
			return
		end
		local scale = scaleRef.current
		if not scale then return end
		scale.Scale = if props.selected then 0.965 else 1.025
		local tween = TweenService:Create(
			scale,
			TweenInfo.new(0.22, Enum.EasingStyle.Back, Enum.EasingDirection.Out),
			{ Scale = 1 }
		)
		tween:Play()
		return function()
			tween:Cancel()
		end
	end, { props.selected })

	local function onStateChanged(state)
		setHovered(
			state == ControlState.Hover
				or state == ControlState.Pressed
				or state == ControlState.Selected
				or state == ControlState.SelectedPressed
		)
	end

	return React.createElement("CanvasGroup", {
		LayoutOrder = props.layoutOrder,
		Size = UDim2.new(0.5, -6, 0, 54),
		BackgroundTransparency = 1,
		GroupTransparency = 1,
		ref = groupRef,
	}, {
		Scale = React.createElement("UIScale", {
			Scale = 0.94,
			ref = scaleRef,
		}),
		Card = React.createElement(View, {
			Position = UDim2.fromOffset(1, 1),
			Size = UDim2.new(1, -2, 1, -2),
			backgroundStyle = colorStyle(categoryColor, if props.selected then 0.68 elseif hovered then 0.76 else 0.88),
			cornerRadius = UDim.new(0, 10),
			stroke = {
				Color = categoryColor,
				Thickness = if hovered or props.selected then 2 else 1,
				Transparency = if hovered or props.selected then 0.05 else 0.45,
			},
			padding = {
				left = UDim.new(0, 12),
				right = UDim.new(0, 12),
				top = UDim.new(0, 7),
				bottom = UDim.new(0, 7),
			},
			layout = {
				FillDirection = Enum.FillDirection.Vertical,
				Padding = UDim.new(0, 2),
				SortOrder = Enum.SortOrder.LayoutOrder,
			},
			selection = { Selectable = true },
			onStateChanged = onStateChanged,
			onActivated = props.onActivated,
			testId = `--lexi-keyword-{string.lower(keyword.type)}`,
		}, {
			Word = React.createElement(Text, {
				LayoutOrder = 1,
				Size = UDim2.new(1, 0, 0, 18),
				Text = keyword.word,
				TextXAlignment = Enum.TextXAlignment.Left,
				fontStyle = fontStyle(15),
				textStyle = colorStyle(CORE_TEXT),
			}),
			Metadata = React.createElement(Text, {
				LayoutOrder = 2,
				Size = UDim2.new(1, 0, 0, 15),
				Text = string.format("%s  ·  %d%%", keyword.type, confidence),
				TextXAlignment = Enum.TextXAlignment.Left,
				fontStyle = fontStyle(12),
				textStyle = colorStyle(categoryColor),
			}),
		}),
	})
end

local function AnimatedAnalysisText(props: {text: string, animationKey: string, isError: boolean}): React.ReactElement
	local groupRef = React.useRef(nil :: CanvasGroup?)

	React.useEffect(function()
		local group = groupRef.current
		if not group then return end
		group.GroupTransparency = 1
		local tween = TweenService:Create(
			group,
			TweenInfo.new(0.28, Enum.EasingStyle.Quad, Enum.EasingDirection.Out),
			{ GroupTransparency = 0 }
		)
		tween:Play()
		return function()
			tween:Cancel()
		end
	end, { props.animationKey })

	return React.createElement("CanvasGroup", {
		Size = UDim2.fromScale(1, 1),
		BackgroundTransparency = 1,
		GroupTransparency = 1,
		ref = groupRef,
	}, {
		Text = React.createElement(Text, {
			Size = UDim2.fromScale(1, 1),
			Text = props.text,
			RichText = true,
			TextWrapped = true,
			TextXAlignment = Enum.TextXAlignment.Left,
			TextYAlignment = Enum.TextYAlignment.Center,
			fontStyle = fontStyle(16),
			textStyle = colorStyle(if props.isError then Color3.fromHex("#FF6B6B") else CORE_TEXT),
		}),
	})
end

local function ChatBubble(props: {message: ChatMessage, layoutOrder: number}): React.ReactElement
	local isUser = props.message.role == "user"
	local groupRef = React.useRef(nil :: CanvasGroup?)

	React.useEffect(function()
		local group = groupRef.current
		if not group then return end
		group.GroupTransparency = 1
		group.Position = UDim2.fromOffset(if isUser then 8 else -8, 0)
		local tween = TweenService:Create(
			group,
			TweenInfo.new(0.22, Enum.EasingStyle.Quad, Enum.EasingDirection.Out),
			{ GroupTransparency = 0, Position = UDim2.fromOffset(0, 0) }
		)
		tween:Play()
		return function() tween:Cancel() end
	end, {})

	return React.createElement("CanvasGroup", {
		LayoutOrder = props.layoutOrder,
		Size = UDim2.new(1, 0, 0, 0),
		AutomaticSize = Enum.AutomaticSize.Y,
		BackgroundTransparency = 1,
		ref = groupRef,
	}, {
		Bubble = React.createElement("Frame", {
			AnchorPoint = Vector2.new(if isUser then 1 else 0, 0),
			Position = UDim2.fromScale(if isUser then 1 else 0, 0),
			Size = UDim2.new(0.82, 0, 0, 0),
			AutomaticSize = Enum.AutomaticSize.Y,
			BackgroundColor3 = if isUser then Color3.fromHex("#2855D9") else CORE_SURFACE,
			BackgroundTransparency = if isUser then 0.08 else 0,
			BorderSizePixel = 0,
		}, {
			Corner = React.createElement("UICorner", { CornerRadius = UDim.new(0, 10) }),
			Stroke = React.createElement("UIStroke", {
				Color = if isUser then CORE_BLUE else CORE_BORDER,
				Transparency = 0.45,
				Thickness = 1,
			}),
			Padding = React.createElement("UIPadding", {
				PaddingTop = UDim.new(0, 9), PaddingBottom = UDim.new(0, 9),
				PaddingLeft = UDim.new(0, 12), PaddingRight = UDim.new(0, 12),
			}),
			Content = React.createElement("TextLabel", {
				Size = UDim2.new(1, 0, 0, 0),
				AutomaticSize = Enum.AutomaticSize.Y,
				BackgroundTransparency = 1,
				Font = Enum.Font.BuilderSansMedium,
				Text = string.format("%s\n%s", if isUser then "YOU" else "LOAFRBX", props.message.text),
				TextColor3 = CORE_TEXT,
				TextSize = 14,
				TextTransparency = 0,
				TextWrapped = true,
				TextXAlignment = Enum.TextXAlignment.Left,
				TextYAlignment = Enum.TextYAlignment.Top,
			}),
		}),
	})
end

local function RawResponseModal(props: {rawText: string, onDismiss: () -> ()}): React.ReactElement
	local overlayRef = React.useRef(nil :: CanvasGroup?)
	local panelRef = React.useRef(nil :: CanvasGroup?)
	local closing = React.useRef(false)

	React.useEffect(function()
		local overlay = overlayRef.current
		local panel = panelRef.current
		if not overlay or not panel then return end
		overlay.GroupTransparency = 1
		panel.Position = UDim2.fromScale(0.5, 0.53)
		TweenService:Create(overlay, TweenInfo.new(0.2), { GroupTransparency = 0 }):Play()
		TweenService:Create(
			panel,
			TweenInfo.new(0.26, Enum.EasingStyle.Quart, Enum.EasingDirection.Out),
			{ Position = UDim2.fromScale(0.5, 0.5) }
		):Play()
	end, {})

	local dismiss = function()
		if closing.current then return end
		closing.current = true
		local overlay = overlayRef.current
		local panel = panelRef.current
		if overlay then
			TweenService:Create(overlay, TweenInfo.new(0.17), { GroupTransparency = 1 }):Play()
		end
		if panel then
			TweenService:Create(
				panel,
				TweenInfo.new(0.17, Enum.EasingStyle.Quad, Enum.EasingDirection.In),
				{ Position = UDim2.fromScale(0.5, 0.53) }
			):Play()
		end
		task.delay(0.18, props.onDismiss)
	end

	return React.createElement("CanvasGroup", {
		Size = UDim2.fromScale(1, 1),
		BackgroundColor3 = Color3.new(0, 0, 0),
		BackgroundTransparency = 0.32,
		GroupTransparency = 1,
		ZIndex = 100,
		ref = overlayRef,
	}, {
		PanelMotion = React.createElement("CanvasGroup", {
			AnchorPoint = Vector2.new(0.5, 0.5),
			Position = UDim2.fromScale(0.5, 0.53),
			Size = UDim2.new(0.82, 0, 0, 470),
			BackgroundTransparency = 1,
			ZIndex = 101,
			ref = panelRef,
		}, {
			Constraint = React.createElement("UISizeConstraint", {
				MinSize = Vector2.new(340, 420),
				MaxSize = Vector2.new(620, 470),
			}),
			Panel = React.createElement(View, {
				Size = UDim2.fromScale(1, 1),
				backgroundStyle = colorStyle(CORE_BACKGROUND, 0.04),
				cornerRadius = UDim.new(0, 12),
				stroke = { Color = CORE_BORDER, Thickness = 1, Transparency = 0.05 },
				padding = 20,
				layout = {
					FillDirection = Enum.FillDirection.Vertical,
					Padding = UDim.new(0, 12),
					SortOrder = Enum.SortOrder.LayoutOrder,
				},
			}, {
				Title = React.createElement(Text, {
					LayoutOrder = 1,
					Size = UDim2.new(1, 0, 0, 26),
					Text = "Raw server response",
					TextXAlignment = Enum.TextXAlignment.Left,
					fontStyle = fontStyle(21),
					textStyle = colorStyle(CORE_TEXT),
				}),
				Subtitle = React.createElement(Text, {
					LayoutOrder = 2,
					Size = UDim2.new(1, 0, 0, 18),
					Text = "Developer view · returned directly by the Roblox server",
					TextXAlignment = Enum.TextXAlignment.Left,
					fontStyle = fontStyle(13),
					textStyle = colorStyle(CORE_MUTED),
				}),
				Code = React.createElement("ScrollingFrame", {
					LayoutOrder = 3,
					Size = UDim2.new(1, 0, 1, -126),
					AutomaticCanvasSize = Enum.AutomaticSize.XY,
					BackgroundColor3 = Color3.fromHex("#111314"),
					BackgroundTransparency = 0.05,
					BorderSizePixel = 0,
					CanvasSize = UDim2.fromOffset(0, 0),
					ScrollBarImageColor3 = CORE_BLUE,
					ScrollBarThickness = 4,
				}, {
					Corner = React.createElement("UICorner", { CornerRadius = UDim.new(0, 8) }),
					Padding = React.createElement("UIPadding", {
						PaddingBottom = UDim.new(0, 14),
						PaddingLeft = UDim.new(0, 14),
						PaddingRight = UDim.new(0, 14),
						PaddingTop = UDim.new(0, 14),
					}),
					Text = React.createElement("TextLabel", {
						AutomaticSize = Enum.AutomaticSize.XY,
						BackgroundTransparency = 1,
						Font = Enum.Font.RobotoMono,
						Text = props.rawText,
						TextColor3 = Color3.fromHex("#D7E7F0"),
						TextSize = 13,
						TextXAlignment = Enum.TextXAlignment.Left,
						TextYAlignment = Enum.TextYAlignment.Top,
					}),
				}),
				Okay = React.createElement(Button, {
					LayoutOrder = 4,
					text = "Okay",
					size = InputSize.Large,
					variant = ButtonVariant.Emphasis,
					width = UDim.new(1, 0),
					onActivated = dismiss,
					testId = "--lexi-raw-okay",
				}),
			}),
		}),
	})
end

local function App(): React.ReactElement?
	local activeTab, setActiveTab = React.useState("entities")
	local inputText, setInputText = React.useState("Alex ate sushi in Tokyo tonight")
	local chatInput, setChatInput = React.useState("")
	local analysis, setAnalysis = React.useState(nil :: Analysis?)
	local generation, setGeneration = React.useState(nil :: Generation?)
	local analysisRaw, setAnalysisRaw = React.useState(nil :: any)
	local generationRaw, setGenerationRaw = React.useState(nil :: any)
	local chatMessages, setChatMessages = React.useState({
		{ role = "assistant", text = "hello. i am LoafRBX. say something and i will probably judge it." },
	} :: {ChatMessage})
	local chatScrollRef = React.useRef(nil :: ScrollingFrame?)
	local selectedKeyword, setSelectedKeyword = React.useState(nil :: Keyword?)
	local rawModalOpen, setRawModalOpen = React.useState(false)
	local analysisVersion, setAnalysisVersion = React.useState(0)
	local viewportWidth, setViewportWidth = React.useState(
		if Workspace.CurrentCamera then Workspace.CurrentCamera.ViewportSize.X else 0
	)
	local errorText, setErrorText = React.useState(nil :: string?)
	local chatError, setChatError = React.useState(nil :: string?)
	local isLoading, setIsLoading = React.useState(false)

	local trackedKeywords = supportedKeywords(if analysis then analysis.keywords else nil)
	local entityColumns = if viewportWidth >= 760 then 3 else 2
	local currentRaw = if activeTab == "chat" then generationRaw else analysisRaw

	React.useEffect(function()
		local viewportConnection: RBXScriptConnection? = nil
		local cameraConnection: RBXScriptConnection? = nil

		local function watchCamera()
			if viewportConnection then viewportConnection:Disconnect() end
			local camera = Workspace.CurrentCamera
			if not camera then
				setViewportWidth(0)
				return
			end
			local function updateWidth()
				setViewportWidth(camera.ViewportSize.X)
			end
			updateWidth()
			viewportConnection = camera:GetPropertyChangedSignal("ViewportSize"):Connect(updateWidth)
		end

		watchCamera()
		cameraConnection = Workspace:GetPropertyChangedSignal("CurrentCamera"):Connect(watchCamera)
		return function()
			if viewportConnection then viewportConnection:Disconnect() end
			if cameraConnection then cameraConnection:Disconnect() end
		end
	end, {})

	React.useEffect(function()
		if activeTab ~= "chat" then return end
		task.defer(function()
			local scroll = chatScrollRef.current
			if not scroll then return end
			scroll.CanvasPosition = Vector2.new(0, math.max(0, scroll.AbsoluteCanvasSize.Y - scroll.AbsoluteWindowSize.Y))
		end)
	end, { activeTab, #chatMessages, isLoading })

	local randomize = React.useCallback(function()
		local nextText = inputText
		for _ = 1, 5 do
			local candidate = RANDOM_EXAMPLES[promptRandom:NextInteger(1, #RANDOM_EXAMPLES)]
			if candidate ~= inputText then
				nextText = candidate
				break
			end
		end
		setInputText(nextText)
		setAnalysis(nil)
		setAnalysisRaw(nil)
		setSelectedKeyword(nil)
		setRawModalOpen(false)
		setErrorText(nil)
	end, { inputText })

	local submit = React.useCallback(function()
		if isLoading then return end
		setIsLoading(true)
		setSelectedKeyword(nil)
		setAnalysisRaw(nil)
		setErrorText(nil)

		task.spawn(function()
			local ok, result = pcall(function()
				return analyzeText:InvokeServer(inputText)
			end)
			if not ok then
				setAnalysis(nil)
				setErrorText("The server could not analyze this message.")
			elseif not result.ok then
				setAnalysis(nil)
				setAnalysisRaw(result)
				setErrorText(`Server response: {tostring(result.error)}`)
			else
				setAnalysis(result :: Analysis)
				setAnalysisRaw(result)
				setAnalysisVersion(os.clock())
			end
			setIsLoading(false)
		end)
	end, { inputText, isLoading })

	local askLoaf = React.useCallback(function()
		if isLoading then return end
		local prompt = chatInput:match("^%s*(.-)%s*$")
		if not prompt or prompt == "" then
			setChatError("Type a message first.")
			return
		end
		setIsLoading(true)
		setGeneration(nil)
		setGenerationRaw(nil)
		setChatError(nil)
		setChatInput("")
		setChatMessages(function(previous: {ChatMessage})
			local nextMessages = table.clone(previous)
			table.insert(nextMessages, { role = "user", text = prompt })
			return nextMessages
		end)

		task.spawn(function()
			local ok, result = pcall(function()
				return generateText:InvokeServer(prompt)
			end)
			if not ok then
				setGeneration(nil)
				setGenerationRaw(nil)
				setChatError("The server could not generate a reply.")
			elseif not result.ok then
				setGeneration(nil)
				setGenerationRaw(result)
				setChatError(`Server response: {tostring(result.error)}`)
			else
				setGeneration(result :: Generation)
				setGenerationRaw(result)
				setChatMessages(function(previous: {ChatMessage})
					local nextMessages = table.clone(previous)
					table.insert(nextMessages, { role = "assistant", text = result.response })
					return nextMessages
				end)
				setAnalysisVersion(os.clock())
			end
			setIsLoading(false)
		end)
	end, { chatInput, isLoading })

	local keywordNodes = {}
	for index, keyword in ipairs(trackedKeywords) do
		keywordNodes[`Keyword_{index}`] = React.createElement(KeywordNode, {
			keyword = keyword,
			layoutOrder = index,
			selected = selectedKeyword == keyword,
			onActivated = function()
				setSelectedKeyword(if selectedKeyword == keyword then nil else keyword)
			end,
		})
	end
	local chatNodes = {}
	for index, message in ipairs(chatMessages) do
		chatNodes[`Message_{index}`] = React.createElement(ChatBubble, {
			message = message,
			layoutOrder = index,
		})
	end
	if isLoading and activeTab == "chat" then
		chatNodes.Thinking = React.createElement(ChatBubble, {
			message = { role = "assistant", text = "thinking on the server…" },
			layoutOrder = #chatMessages + 1,
		})
	end

	local resultText = "Analyze a message to see categorized entities."
	if errorText then
		resultText = escapeRichText(errorText)
	elseif analysis then
		resultText = highlightedText(analysis.text, trackedKeywords)
		if selectedKeyword then
			local confidence = math.clamp(math.floor(selectedKeyword.typeConfidence * 100 + 0.5), 0, 100)
			resultText ..= string.format(
				'\n<font color="#A7A7A7" size="14">Selected: <b>%s</b>  ·  %s  ·  %d%%  ·  characters %d–%d</font>',
				escapeRichText(selectedKeyword.word),
				selectedKeyword.type,
				confidence,
				selectedKeyword.start,
				selectedKeyword.finish
			)
		end
	end
	local resultAnimationKey = string.format(
		"%.6f:%s",
		analysisVersion,
		if selectedKeyword then selectedKeyword.word else "none"
	)
	local rawResponseText = if currentRaw then prettyJson(currentRaw) else "{}"

	return React.createElement("ScreenGui", {
		Name = "LexiDemo",
		DisplayOrder = 20,
		IgnoreGuiInset = true,
		ResetOnSpawn = false,
		ZIndexBehavior = Enum.ZIndexBehavior.Sibling,
	}, {
		Backdrop = React.createElement("Frame", {
			Name = "Backdrop",
			Size = UDim2.fromScale(1, 1),
			BackgroundColor3 = Color3.fromRGB(0, 0, 0),
			BackgroundTransparency = 0.3,
			BorderSizePixel = 0,
		}, {
			Panel = React.createElement(View, {
				Name = "Panel",
				AnchorPoint = Vector2.new(0.5, 0.5),
				Position = UDim2.fromScale(0.5, 0.5),
				Size = UDim2.new(0.9, 0, 0, 650),
				backgroundStyle = colorStyle(CORE_BACKGROUND, 0.15),
				cornerRadius = UDim.new(0, 12),
				stroke = { Color = CORE_BORDER, Thickness = 1, Transparency = 0.15 },
				padding = 24,
				layout = {
					FillDirection = Enum.FillDirection.Vertical,
					Padding = UDim.new(0, 10),
					SortOrder = Enum.SortOrder.LayoutOrder,
				},
				sizeConstraint = {
					MinSize = Vector2.new(350, 560),
					MaxSize = Vector2.new(680, 680),
				},
				testId = "--lexi-foundation-panel",
			}, {
				Header = React.createElement(View, {
					LayoutOrder = 1,
					Size = UDim2.new(1, 0, 0, 40),
					layout = {
						FillDirection = Enum.FillDirection.Horizontal,
						HorizontalFlex = Enum.UIFlexAlignment.SpaceBetween,
						VerticalAlignment = Enum.VerticalAlignment.Center,
						SortOrder = Enum.SortOrder.LayoutOrder,
					},
				}, {
					Brand = React.createElement(View, {
						LayoutOrder = 1,
						Size = UDim2.fromScale(1, 1),
						layout = {
							FillDirection = Enum.FillDirection.Horizontal,
							Padding = UDim.new(0, 10),
							VerticalAlignment = Enum.VerticalAlignment.Center,
							SortOrder = Enum.SortOrder.LayoutOrder,
						},
					}, {
						Title = React.createElement(Text, {
							LayoutOrder = 1,
							AutomaticSize = Enum.AutomaticSize.XY,
							Text = "Lexi v2",
							fontStyle = fontStyle(23),
							textStyle = colorStyle(CORE_TEXT),
						}),
						Status = React.createElement(Badge, {
							LayoutOrder = 2,
							text = "On-Server",
							variant = BadgeVariant.Success,
							testId = "--lexi-server-status",
						}),
					}),
				}),
				Subtitle = React.createElement(Text, {
					LayoutOrder = 2,
					Size = UDim2.new(1, 0, 0, 20),
					Text = "Lexi entities + LoafRBX chat · fully on-server",
					TextXAlignment = Enum.TextXAlignment.Left,
					TextWrapped = true,
					fontStyle = fontStyle(14),
					textStyle = colorStyle(CORE_MUTED),
				}),
				Tabs = React.createElement(View, {
					LayoutOrder = 3,
					Size = UDim2.new(1, 0, 0, 42),
					layout = { FillDirection = Enum.FillDirection.Horizontal, Padding = UDim.new(0, 8),
						SortOrder = Enum.SortOrder.LayoutOrder },
				}, {
					Entities = React.createElement(Button, {
						LayoutOrder = 1, text = "Entities", size = InputSize.Medium, width = UDim.new(0.5, -4),
						variant = if activeTab == "entities" then ButtonVariant.Emphasis else nil,
						onActivated = function() setActiveTab("entities") setRawModalOpen(false) end,
						testId = "--lexi-tab-entities",
					}),
					Chat = React.createElement(Button, {
						LayoutOrder = 2, text = "Loaf Chat", size = InputSize.Medium, width = UDim.new(0.5, -4),
						variant = if activeTab == "chat" then ButtonVariant.Emphasis else nil,
						onActivated = function() setActiveTab("chat") setRawModalOpen(false) end,
						testId = "--lexi-tab-chat",
					}),
				}),
				EntityContent = if activeTab == "entities" then React.createElement(React.Fragment, nil, {
					Input = React.createElement(TextInput, {
						LayoutOrder = 4, text = inputText, label = "Message",
						placeholder = "Try: Alex ate sushi in Tokyo tonight", size = InputSize.Large,
						width = UDim.new(1, 0), isDisabled = isLoading,
						iconTrailing = { name = BuilderIcons.Icon.TwoArrowsSpinClockwise, onActivated = randomize },
						onChanged = setInputText, onReturnPressed = submit, testId = "--lexi-input",
					}),
					Analyze = React.createElement(Button, {
						LayoutOrder = 5, text = if isLoading then "Analyzing on server…" else "Find entities",
						size = InputSize.Large, variant = ButtonVariant.Emphasis, width = UDim.new(1, 0),
						isDisabled = isLoading, onActivated = submit, testId = "--lexi-analyze",
					}),
					AnalysisHeader = React.createElement(View, {
						LayoutOrder = 6, Size = UDim2.new(1, 0, 0, 32),
						layout = { FillDirection = Enum.FillDirection.Horizontal,
							HorizontalFlex = Enum.UIFlexAlignment.SpaceBetween, VerticalAlignment = Enum.VerticalAlignment.Center,
							SortOrder = Enum.SortOrder.LayoutOrder },
					}, {
						Label = React.createElement(Text, { LayoutOrder = 1, Text = "ANALYSIS", AutomaticSize = Enum.AutomaticSize.XY,
							fontStyle = fontStyle(12), textStyle = colorStyle(CORE_MUTED) }),
						Raw = React.createElement(Button, { LayoutOrder = 2, text = "View raw response", size = InputSize.Small,
							width = UDim.new(0, 146), isDisabled = analysisRaw == nil,
							onActivated = function() setRawModalOpen(true) end, testId = "--lexi-raw-open" }),
					}),
					Output = React.createElement(View, {
						LayoutOrder = 7, Size = UDim2.new(1, 0, 0, 70), backgroundStyle = colorStyle(CORE_SURFACE),
						cornerRadius = UDim.new(0, 10), stroke = { Color = CORE_BORDER, Thickness = 1, Transparency = 0.3 },
						padding = { left = UDim.new(0, 14), right = UDim.new(0, 14) },
					}, { Content = React.createElement(AnimatedAnalysisText, {
						text = resultText, animationKey = resultAnimationKey, isError = errorText ~= nil,
					}) }),
					EntitiesLabel = React.createElement(Text, { LayoutOrder = 8, Size = UDim2.new(1, 0, 0, 18),
						Text = if analysis then `ENTITIES  ·  {#trackedKeywords}` else "ENTITIES",
						TextXAlignment = Enum.TextXAlignment.Left, fontStyle = fontStyle(12), textStyle = colorStyle(CORE_MUTED) }),
					Entities = React.createElement(View, {
						LayoutOrder = 9, Size = UDim2.new(1, 0, 0, 140), ClipsDescendants = true,
						backgroundStyle = colorStyle(CORE_SURFACE, 0.35), cornerRadius = UDim.new(0, 10), padding = 10,
					}, if analysis and #trackedKeywords > 0 then {
						Scroll = React.createElement("ScrollingFrame", { Size = UDim2.fromScale(1, 1),
							AutomaticCanvasSize = Enum.AutomaticSize.Y, BackgroundTransparency = 1, BorderSizePixel = 0,
							CanvasSize = UDim2.fromOffset(0, 0), ScrollBarImageColor3 = CORE_MUTED,
							ScrollBarImageTransparency = 0.35, ScrollBarThickness = 3,
							ScrollingDirection = Enum.ScrollingDirection.Y, VerticalScrollBarInset = Enum.ScrollBarInset.ScrollBar,
						}, { Grid = React.createElement("UIGridLayout", { CellPadding = UDim2.fromOffset(10, 10),
							CellSize = UDim2.new(1 / entityColumns, if entityColumns == 3 then -8 else -7, 0, 54),
							SortOrder = Enum.SortOrder.LayoutOrder }),
							Nodes = React.createElement(React.Fragment, nil, keywordNodes) }),
					} else { Empty = React.createElement(Empty, { AnchorPoint = Vector2.new(0.5, 0.5),
						Position = UDim2.fromScale(0.5, 0.5), Size = UDim2.new(1, -20, 1, -20),
						icon = { name = BuilderIcons.Icon.TagSparkle, size = Foundation.Enums.IconSize.Medium },
						text = if analysis then "No keywords found" else "No analysis yet", testId = "--lexi-empty" }) }),
				}) else nil,
				ChatContent = if activeTab == "chat" then React.createElement(React.Fragment, nil, {
					ChatHeader = React.createElement(View, {
						LayoutOrder = 4, Size = UDim2.new(1, 0, 0, 32),
						layout = { FillDirection = Enum.FillDirection.Horizontal,
							HorizontalFlex = Enum.UIFlexAlignment.SpaceBetween, VerticalAlignment = Enum.VerticalAlignment.Center,
							SortOrder = Enum.SortOrder.LayoutOrder },
					}, {
						Label = React.createElement(Text, { LayoutOrder = 1, AutomaticSize = Enum.AutomaticSize.XY,
							Text = if generation then string.format("LOAFRBX  ·  %.1f MS", generation.inferenceMs) else "LOAFRBX CHAT",
							fontStyle = fontStyle(12), textStyle = colorStyle(CORE_MUTED) }),
						Raw = React.createElement(Button, { LayoutOrder = 2, text = "View raw response", size = InputSize.Small,
							width = UDim.new(0, 146), isDisabled = generationRaw == nil,
							onActivated = function() setRawModalOpen(true) end, testId = "--loaf-raw-open" }),
					}),
					Transcript = React.createElement("ScrollingFrame", {
						LayoutOrder = 5, Size = UDim2.new(1, 0, 0, 274), AutomaticCanvasSize = Enum.AutomaticSize.Y,
						CanvasSize = UDim2.fromOffset(0, 0), BackgroundColor3 = CORE_SURFACE,
						BackgroundTransparency = 0.2, BorderSizePixel = 0, ScrollBarThickness = 3,
						ScrollBarImageColor3 = CORE_BLUE, VerticalScrollBarInset = Enum.ScrollBarInset.ScrollBar,
						ref = chatScrollRef,
					}, {
						Corner = React.createElement("UICorner", { CornerRadius = UDim.new(0, 10) }),
						Padding = React.createElement("UIPadding", { PaddingTop = UDim.new(0, 12),
							PaddingBottom = UDim.new(0, 12), PaddingLeft = UDim.new(0, 12), PaddingRight = UDim.new(0, 12) }),
						Layout = React.createElement("UIListLayout", { Padding = UDim.new(0, 9), SortOrder = Enum.SortOrder.LayoutOrder }),
						Messages = React.createElement(React.Fragment, nil, chatNodes),
					}),
					ChatError = if chatError then React.createElement(Text, { LayoutOrder = 6, Size = UDim2.new(1, 0, 0, 18),
						Text = chatError, TextXAlignment = Enum.TextXAlignment.Left, fontStyle = fontStyle(12),
						textStyle = colorStyle(Color3.fromHex("#FF6B6B")) }) else nil,
					Composer = React.createElement(TextInput, { LayoutOrder = 7, text = chatInput, label = "Message Loaf",
						placeholder = "Say something to LoafRBX", size = InputSize.Large, width = UDim.new(1, 0),
						isDisabled = isLoading, onChanged = setChatInput, onReturnPressed = askLoaf, testId = "--loaf-input" }),
					Send = React.createElement(Button, { LayoutOrder = 8,
						text = if isLoading then "Thinking on server…" else "Send message", size = InputSize.Large,
						variant = ButtonVariant.Emphasis, width = UDim.new(1, 0), isDisabled = isLoading,
						onActivated = askLoaf, testId = "--loaf-send" }),
				}) else nil,
			}),
		}),
		RawModal = if rawModalOpen then React.createElement(RawResponseModal, {
			rawText = rawResponseText,
			onDismiss = function()
				setRawModalOpen(false)
			end,
		}) else nil,
	})
end

local host = Instance.new("Folder")
host.Name = "LexiFoundationRoot"
host.Parent = playerGui

local root = ReactRoblox.createRoot(host)
root:render(React.createElement(FoundationProvider, {
	theme = Theme.Dark,
}, {
	App = React.createElement(App),
}))
